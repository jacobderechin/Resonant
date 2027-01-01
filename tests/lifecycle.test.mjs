import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { copyFileSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

const root = fileURLToPath(new URL("../", import.meta.url));
const quote = value => `'${value.replaceAll("'", "''")}'`;

test("launcher records only elapsed milestones and scopes the shared clock to API and desktop", { skip: process.platform !== "win32" }, t => {
  const fixture = mkdtempSync(path.join(os.tmpdir(), "resonant-startup-"));
  t.after(() => {
    assert.equal(path.dirname(fixture), path.resolve(os.tmpdir()));
    rmSync(fixture, { recursive: true, force: true });
  });
  for (const dir of ["desktop", "scripts", "dist/client"]) mkdirSync(path.join(fixture, dir), { recursive: true });
  for (const file of ["start.ps1", "desktop/processes.ps1", "desktop/readiness.ps1"]) {
    copyFileSync(path.join(root, file), path.join(fixture, file));
  }
  writeFileSync(path.join(fixture, "dist/client/index.html"), "");
  writeFileSync(path.join(fixture, "scripts/python.ps1"), "$global:LASTEXITCODE = 0");
  writeFileSync(path.join(fixture, "scripts/runtime.ps1"), `
$python = Join-Path $PSScriptRoot 'python.ps1'
$ResonantNode = 'mock-node'
$ResonantElectron = 'mock-electron'
function Assert-ResonantPython { param($Interpreter) if ($Interpreter -ne $python) { throw 'Unexpected Python' } }
function Assert-ResonantNode {}
function Assert-ResonantElectron {}
function Test-ResonantApiListening { $global:polls += 1; return $global:polls -gt 1 }
`);
  const script = `
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath ${quote(fixture)}
$env:RESONANT_STARTUP_EPOCH_MS = 'original'
$env:RESONANT_LAUNCH_TOKEN = 'original'
$global:epochs = @()
$global:polls = 0
$global:verified = @()
$global:processes = @{}
function Get-Process { param([int]$Id, $ErrorAction) return $global:processes[$Id] }
function Start-Process {
    param($FilePath, $ArgumentList, $WorkingDirectory, $WindowStyle, $RedirectStandardOutput, $RedirectStandardError, [switch]$PassThru)
    $id = 101 + $global:epochs.Count
    $global:epochs += $env:RESONANT_STARTUP_EPOCH_MS
    $process = [PSCustomObject]@{ Id = $id; StartTime = [DateTime]::UtcNow }
    $global:processes[$id] = $process
    if ($id -eq 101) {
        $global:token = $env:RESONANT_LAUNCH_TOKEN
        @{ id = $id; started_at_ticks = $process.StartTime.Ticks.ToString() } | ConvertTo-Json | Set-Content -LiteralPath $env:RESONANT_PROCESS_IDENTITY_FILE
    }
    return $process
}
function Invoke-WebRequest {
    param($Uri, [switch]$UseBasicParsing, $TimeoutSec)
    $service = if ($Uri.Contains(':8765/')) { 'resonant-api' } else { 'resonant-ui' }
    $global:verified += $service
    $content = @{ service = $service; protocol = 1 } | ConvertTo-Json -Compress
    return [PSCustomObject]@{ StatusCode = 200; Content = $content; Headers = @{'X-Resonant-Instance' = $global:token} }
}
$start = [DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds() - 500
& ./start.ps1 -DetachedWorker -ParentStartMs $start
if ($global:polls -ne 2 -or ($global:verified -join ',') -ne 'resonant-api,resonant-ui') { throw 'Invalid readiness checks' }
if (($global:epochs -join ',') -ne "$start,original,$start") { throw 'Invalid startup clock handoff' }
if ($env:RESONANT_STARTUP_EPOCH_MS -ne 'original' -or $env:RESONANT_LAUNCH_TOKEN -ne 'original') { throw 'Environment leaked' }
$prior = Get-Content -Raw -LiteralPath '.data/logs/startup.log'
& ./start.ps1 -DetachedWorker
if ($global:epochs.Count -ne 4 -or $global:epochs[3]) { throw 'Existing desktop received a stale clock' }
if ((Get-Content -Raw -LiteralPath '.data/logs/startup.log') -ne $prior) { throw 'Existing session timings changed' }
`;
  const result = spawnSync("powershell.exe", ["-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-Command", script],
    { encoding: "utf8", windowsHide: true, timeout: 15000 });
  assert.equal(result.status, 0, result.stderr || result.stdout);
  const timings = readFileSync(path.join(fixture, ".data/logs/startup.log"), "utf8").trim().split(/\r?\n/).map(line => JSON.parse(line));
  assert.deepEqual(timings.map(row => row.stage), [
    "preflight", "api_launched", "api_registered", "frontend_launched", "services_ready", "electron_started",
  ]);
  let previous = 500;
  for (const row of timings) {
    assert.deepEqual(Object.keys(row), ["stage", "elapsed_ms"]);
    assert.ok(Number.isSafeInteger(row.elapsed_ms) && row.elapsed_ms >= previous);
    previous = row.elapsed_ms;
  }
});

for (const matchingSidecar of [true, false]) test(`shutdown rejects reused, legacy, and fallback PIDs with a ${matchingSidecar ? "matching" : "stale"} API sidecar`, { skip: process.platform !== "win32" }, () => {
  const fixture = mkdtempSync(path.join(os.tmpdir(), "resonant-lifecycle-"));
  try {
    mkdirSync(path.join(fixture, "desktop"));
    mkdirSync(path.join(fixture, ".data"));
    copyFileSync(path.join(root, "desktop", "processes.ps1"), path.join(fixture, "desktop", "processes.ps1"));
    copyFileSync(path.join(root, "stop.ps1"), path.join(fixture, "stop.ps1"));
    const script = `
$ErrorActionPreference = 'Stop'
$original = [DateTime]::Parse('2026-01-01T00:00:00Z').ToUniversalTime()
$global:fakeProcesses = @{
    101 = [PSCustomObject]@{ Id = 101; StartTime = $original.AddMinutes(1) }
    102 = [PSCustomObject]@{ Id = 102; StartTime = $original }
    103 = [PSCustomObject]@{ Id = 103; StartTime = $original }
    105 = [PSCustomObject]@{ Id = 105; StartTime = $original }
    106 = [PSCustomObject]@{ Id = 106; StartTime = $original${matchingSidecar ? "" : ".AddMinutes(1)"} }
}
$global:stopped = @()
function Get-Process { param([int]$Id, $ErrorAction) return $global:fakeProcesses[$Id] }
function Stop-Process {
    param($InputObject, [switch]$Force, $ErrorAction)
    $global:stopped += $InputObject.Id
    $global:fakeProcesses.Remove([int]$InputObject.Id)
}
$state = @{
    desktop = @{ id = 101; started_at_ticks = $original.Ticks.ToString() }
    api = @{ id = 102; started_at_ticks = $original.Ticks.ToString() }
    api_launcher = 103
    frontend = @{ id = 104; started_at_ticks = $original.Ticks.ToString() }
    started_at = $original.ToString('o')
}
$state | ConvertTo-Json | Set-Content -LiteralPath ${quote(path.join(fixture, ".data", "processes.json"))}
'105' | Set-Content -LiteralPath ${quote(path.join(fixture, ".data", "api.pid"))}
'103' | Set-Content -LiteralPath ${quote(path.join(fixture, ".data", "frontend.pid"))}
@{ id = 106; started_at_ticks = $original.Ticks.ToString() } | ConvertTo-Json | Set-Content -LiteralPath ${quote(path.join(fixture, ".data", "api-process.json"))}
& ${quote(path.join(fixture, "stop.ps1"))}
@{ stopped = @($global:stopped); surviving = @($global:fakeProcesses.Keys | Sort-Object) } | ConvertTo-Json -Compress | Set-Content -LiteralPath ${quote(path.join(fixture, "result.json"))}
`;
    const result = spawnSync("powershell.exe", ["-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-Command", script], { encoding: "utf8", windowsHide: true });
    assert.equal(result.status, 0, result.stderr || result.stdout);
    const report = JSON.parse(readFileSync(path.join(fixture, "result.json"), "utf8").replace(/^\uFEFF/, ""));
    assert.deepEqual(report.stopped, matchingSidecar ? [102, 106] : [102]);
    assert.deepEqual(report.surviving, matchingSidecar ? [101, 103, 105] : [101, 103, 105, 106]);
  } finally {
    assert.equal(path.dirname(fixture), path.resolve(os.tmpdir()));
    rmSync(fixture, { recursive: true, force: true });
  }
});

test("desktop shutdown leaves a new launch alone and waits only for its own services", { skip: process.platform !== "win32" }, t => {
  const fixture = mkdtempSync(path.join(os.tmpdir(), "resonant-owned-stop-"));
  t.after(() => {
    assert.equal(path.dirname(fixture), path.resolve(os.tmpdir()));
    rmSync(fixture, { recursive: true, force: true });
  });
  mkdirSync(path.join(fixture, "desktop"));
  mkdirSync(path.join(fixture, ".data"));
  for (const name of ["desktop/processes.ps1", "stop.ps1"]) {
    copyFileSync(path.join(root, name), path.join(fixture, name));
  }
  const script = `
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath ${quote(fixture)}
$global:stopped = @()
function Get-Process {
    param([int]$Id, $ErrorAction)
    if ($global:stopped -notcontains $Id) {
        return [PSCustomObject]@{ Id = $Id; StartTime = [DateTime]::Parse('2026-01-01T00:00:00Z') }
    }
}
function Stop-Process {
    param($InputObject, [switch]$Force, $ErrorAction)
    $global:stopped += $InputObject.Id
}
$ticks = [DateTime]::Parse('2026-01-01T00:00:00Z').ToUniversalTime().Ticks.ToString()
$state = @{
    launch_token = 'a' * 32
    desktop = @{ id = 101; started_at_ticks = $ticks }
    api = @{ id = 102; started_at_ticks = $ticks }
    api_launcher = @{ id = 103; started_at_ticks = $ticks }
    frontend = @{ id = 104; started_at_ticks = $ticks }
}
$state | ConvertTo-Json | Set-Content -LiteralPath '.data/processes.json'
@{ id = 105; started_at_ticks = $ticks } | ConvertTo-Json | Set-Content -LiteralPath '.data/api-process.json'
& ./stop.ps1 -ExpectedLaunchToken ('b' * 32)
if ($global:stopped.Count -or -not (Test-Path '.data/processes.json')) { throw 'Stale owner affected the new launch' }
& ./stop.ps1 -ExpectedLaunchToken ('a' * 32)
if (Test-Path '.data/processes.json') { throw 'Did not clear owned process state' }
if (($global:stopped -join ',') -ne '102,103,104') { throw "Wrong identities stopped $global:stopped" }
`;
  const result = spawnSync("powershell.exe", ["-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-Command", script], { encoding: "utf8", windowsHide: true });
  assert.equal(result.status, 0, result.stderr || result.stdout);
});
