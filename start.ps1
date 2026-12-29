[CmdletBinding()]
param(
    [switch]$NoBrowser,
    [switch]$Development,
    [switch]$DetachedWorker,
    [long]$ParentStartMs = 0
)

$ErrorActionPreference = "Stop"
$startupClock = [Diagnostics.Stopwatch]::StartNew()
$startupEpochMs = [DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds()
$startupOffsetMs = 0
if ($DetachedWorker -and $ParentStartMs -gt ($startupEpochMs - 150000) -and $ParentStartMs -le $startupEpochMs) {
    $startupOffsetMs = $startupEpochMs - $ParentStartMs
    $startupEpochMs = $ParentStartMs
}
$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
. (Join-Path $projectRoot "desktop\processes.ps1")
. (Join-Path $projectRoot "desktop\readiness.ps1")
$python = Join-Path $projectRoot ".venv\Scripts\python.exe"
. (Join-Path $projectRoot "scripts\runtime.ps1")
Assert-ResonantNode
if (-not $NoBrowser) { Assert-ResonantElectron }

$processPath = $env:Path
[System.Environment]::SetEnvironmentVariable("PATH", $null, "Process")
[System.Environment]::SetEnvironmentVariable("Path", $processPath, "Process")

if (-not (Test-Path -LiteralPath $python)) {
    throw "Missing .venv. Follow the Python setup in README.md."
}
& $python -I -B -V | Out-Null
if ($LASTEXITCODE -ne 0) {
    throw "The .venv interpreter is unavailable. Follow the Python environment repair steps in README.md."
}
$preflightMs = $startupOffsetMs + $startupClock.ElapsedMilliseconds

$dataDir = Join-Path $projectRoot ".data"
New-Item -ItemType Directory -Force -Path $dataDir | Out-Null
$statePath = Join-Path $dataDir "processes.json"
$apiPidPath = Join-Path $dataDir "api.pid"
$frontendPidPath = Join-Path $dataDir "frontend.pid"
$apiIdentityPath = Join-Path $dataDir "api-process.json"

function Write-ResonantStartupTime {
    param([string]$Stage, [long]$ElapsedMs = ($startupOffsetMs + $startupClock.ElapsedMilliseconds))
    try {
        $line = [ordered]@{stage = $Stage; elapsed_ms = $ElapsedMs} | ConvertTo-Json -Compress
        if ($Stage -eq 'preflight') {
            [IO.File]::WriteAllText($startupLog, $line + [Environment]::NewLine)
        } else {
            [IO.File]::AppendAllText($startupLog, $line + [Environment]::NewLine)
        }
    } catch {}
}

function Start-ResonantDesktop {
    param([Parameter(Mandatory)][string]$InstanceToken, [switch]$NewSession)
    $priorToken = $env:RESONANT_LAUNCH_TOKEN
    $priorEpoch = $env:RESONANT_STARTUP_EPOCH_MS
    try {
        $env:RESONANT_LAUNCH_TOKEN = $InstanceToken
        $env:RESONANT_STARTUP_EPOCH_MS = if ($NewSession) { $startupEpochMs } else { $null }
        return Start-Process `
            -FilePath $ResonantElectron `
            -ArgumentList "desktop/main.mjs" `
            -WorkingDirectory $projectRoot `
            -PassThru
    } finally {
        $env:RESONANT_LAUNCH_TOKEN = $priorToken
        $env:RESONANT_STARTUP_EPOCH_MS = $priorEpoch
    }
}

$existingState = Get-ResonantState $statePath
if (Test-ResonantServices $existingState) {
    if (-not $NoBrowser) {
        $desktop = Start-ResonantDesktop -InstanceToken $existingState.launch_token
        if (Test-Path -LiteralPath $statePath) {
            $state = Get-Content -Raw -LiteralPath $statePath | ConvertFrom-Json
            if (-not (Get-ResonantManagedProcess $state.desktop)) {
                $state | Add-Member -NotePropertyName desktop -NotePropertyValue (Get-ResonantProcessIdentity -Process $desktop) -Force
            }
            $state | ConvertTo-Json | Set-Content -LiteralPath $statePath -Encoding UTF8
        }
    }
    Write-Host "Resonant is already running at http://127.0.0.1:3000/" -ForegroundColor Green
    exit 0
}

if ($env:CODEX_THREAD_ID -and -not $DetachedWorker) {
    $workerArguments = @(
        "-NoProfile",
        "-ExecutionPolicy", "Bypass",
        "-WindowStyle", "Hidden",
        "-File", "`"$($MyInvocation.MyCommand.Path)`"",
        "-DetachedWorker",
        "-ParentStartMs", "$startupEpochMs"
    )
    if ($NoBrowser) {
        $workerArguments += "-NoBrowser"
    }
    if ($Development) {
        $workerArguments += "-Development"
    }
    $shell = New-Object -ComObject Shell.Application
    $shell.ShellExecute(
        "powershell.exe",
        ($workerArguments -join " "),
        $projectRoot,
        "open",
        0
    )
    $deadline = [DateTime]::UtcNow.AddSeconds(150)
    while ([DateTime]::UtcNow -lt $deadline) {
        if (Test-ResonantServices (Get-ResonantState $statePath)) {
            Write-Host "Resonant is running at http://127.0.0.1:3000/" -ForegroundColor Green
            exit 0
        }
        Start-Sleep -Milliseconds 300
    }
    throw "The detached Resonant launcher did not become ready within 150 seconds. See .\logs.ps1."
}

if ((Test-Path -LiteralPath $statePath) -or (Test-Path -LiteralPath $apiIdentityPath)) {
    & (Join-Path $projectRoot "stop.ps1")
}

$logDir = Join-Path $dataDir "logs"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$startupLog = Join-Path $logDir "startup.log"
Write-ResonantStartupTime 'preflight' $preflightMs
$apiOutputLog = Join-Path $logDir "api.log"
$apiErrorLog = Join-Path $logDir "api-error.log"
$frontendOutputLog = Join-Path $logDir "frontend.log"
$frontendErrorLog = Join-Path $logDir "frontend-error.log"
foreach ($logPath in @($apiOutputLog, $apiErrorLog, $frontendOutputLog, $frontendErrorLog)) {
    if (-not (Test-Path -LiteralPath $logPath)) {
        New-Item -ItemType File -Path $logPath | Out-Null
    }
}

$uiArguments = @("desktop/server.mjs")
if ($Development) {
    $uiArguments = @("node_modules/vite/bin/vite.js")
} elseif (-not (Test-Path -LiteralPath (Join-Path $projectRoot "dist\client\index.html"))) {
    throw "Missing compiled interface. Run .\scripts\setup-desktop.ps1."
}

$previousIdentityFile = $env:RESONANT_PROCESS_IDENTITY_FILE
$previousLaunchToken = $env:RESONANT_LAUNCH_TOKEN
$previousEpoch = $env:RESONANT_STARTUP_EPOCH_MS
$launchToken = [Guid]::NewGuid().ToString('N')
$env:RESONANT_PROCESS_IDENTITY_FILE = $apiIdentityPath
$env:RESONANT_LAUNCH_TOKEN = $launchToken
$env:RESONANT_STARTUP_EPOCH_MS = $startupEpochMs
try {
    $api = Start-Process `
        -FilePath $python `
        -ArgumentList "-m", "backend" `
        -WorkingDirectory $projectRoot `
        -WindowStyle Hidden `
        -RedirectStandardOutput $apiOutputLog `
        -RedirectStandardError $apiErrorLog `
        -PassThru
} finally {
    $env:RESONANT_PROCESS_IDENTITY_FILE = $previousIdentityFile
    $env:RESONANT_LAUNCH_TOKEN = $previousLaunchToken
    $env:RESONANT_STARTUP_EPOCH_MS = $previousEpoch
}
Write-ResonantStartupTime 'api_launched'
$processState = @{
    api_launcher = Get-ResonantProcessIdentity -Process $api
    launch_token = $launchToken
    started_at = (Get-Date).ToString("o")
}
$processState | ConvertTo-Json | Set-Content -LiteralPath $statePath -Encoding UTF8

try {
    $identityDeadline = [DateTime]::UtcNow.AddSeconds(20)
    $apiIdentity = $null
    while ([DateTime]::UtcNow -lt $identityDeadline) {
        if (Test-Path -LiteralPath $apiIdentityPath) {
            $candidate = Get-Content -Raw -LiteralPath $apiIdentityPath | ConvertFrom-Json
            if (Get-ResonantManagedProcess $candidate) {
                $apiIdentity = $candidate
                break
            }
        }
        if (-not (Get-ResonantManagedProcess $processState.api_launcher)) { break }
        Start-Sleep -Milliseconds 100
    }
    if (-not $apiIdentity) {
        throw "The API did not register its process identity. See .\logs.ps1."
    }
    Write-ResonantStartupTime 'api_registered'
    $processState.api = $apiIdentity
    $processState | ConvertTo-Json | Set-Content -LiteralPath $statePath -Encoding UTF8

    $env:RESONANT_LAUNCH_TOKEN = $launchToken
    try {
        $frontend = Start-Process `
            -FilePath $ResonantNode `
            -ArgumentList $uiArguments `
            -WorkingDirectory $projectRoot `
            -WindowStyle Hidden `
            -RedirectStandardOutput $frontendOutputLog `
            -RedirectStandardError $frontendErrorLog `
            -PassThru
    } finally {
        $env:RESONANT_LAUNCH_TOKEN = $previousLaunchToken
    }
    Write-ResonantStartupTime 'frontend_launched'
    $frontend.Id | Set-Content -LiteralPath $frontendPidPath -Encoding ascii

    $processState.frontend = Get-ResonantProcessIdentity -Process $frontend
    $processState | ConvertTo-Json | Set-Content -LiteralPath $statePath -Encoding UTF8

    $ready = $false
    $deadline = [DateTime]::UtcNow.AddSeconds(120)
    $fastPollUntil = [DateTime]::UtcNow.AddSeconds(10)
    while ([DateTime]::UtcNow -lt $deadline) {
        if (-not (Get-ResonantManagedProcess $processState.api)) {
            throw "The Resonant API exited early. See .\logs.ps1 and check port 8765."
        }
        if (-not (Get-ResonantManagedProcess $processState.frontend)) {
            throw "The Resonant interface exited before it became ready. Check whether port 3000 is occupied and see .\logs.ps1."
        }
        if ([DateTime]::UtcNow -lt $fastPollUntil -and -not (Test-ResonantApiListening)) {
            Start-Sleep -Milliseconds 75
            continue
        }
        if (Test-ResonantServices $processState) {
            $ready = $true
            break
        }
        Start-Sleep -Milliseconds 300
    }
    if (-not $ready) {
        throw "Resonant did not become ready within 120 seconds. See .\logs.ps1."
    }
    Write-ResonantStartupTime 'services_ready'

    if (-not $NoBrowser) {
        $desktop = Start-ResonantDesktop -InstanceToken $launchToken -NewSession
        Write-ResonantStartupTime 'electron_started'
        $processState.desktop = Get-ResonantProcessIdentity -Process $desktop
        $processState | ConvertTo-Json | Set-Content -LiteralPath $statePath -Encoding UTF8
    }
} catch {
    & (Join-Path $projectRoot "stop.ps1")
    throw
}

Write-Host "Resonant is running at http://127.0.0.1:3000/" -ForegroundColor Green
Write-Host "Local API schema: http://127.0.0.1:8765/api/openapi.json"
Write-Host "Live logs: .\logs.ps1"
if ($NoBrowser) {
    Write-Host "Run .\stop.ps1 to stop the background services."
} else {
    Write-Host "Close the Resonant window to stop the app."
}
