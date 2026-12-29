import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { resolveConfig, isFileLoadingAllowed, normalizePath } from "vite";
import { fileURLToPath } from "node:url";
import test from "node:test";
import { readinessMiddleware } from "../desktop/readiness.mjs";

test("the frontend identifies only its readiness route with its launch token", () => {
  const headers = {};
  let body;
  let forwarded = 0;
  const response = { setHeader(name, value) { headers[name] = value; }, end(value) { body = value; } };
  const middleware = readinessMiddleware("synthetic-instance");
  middleware({ method: "GET", url: "/__resonant/instance" }, response, () => { forwarded += 1; });
  assert.deepEqual(JSON.parse(body), { service: "resonant-ui", protocol: 1 });
  assert.equal(headers["X-Resonant-Instance"], "synthetic-instance");
  assert.equal(headers["Cache-Control"], "no-store");
  middleware({ method: "GET", url: "/" }, response, () => { forwarded += 1; });
  assert.equal(forwarded, 1);
  const anonymous = {};
  readinessMiddleware(undefined)({ method: "GET", url: "/__resonant/instance" }, { setHeader(name, value) { anonymous[name] = value; }, end() {} }, () => {});
  assert.equal(anonymous["X-Resonant-Instance"], undefined);
});

test("Vite development serves only frontend files on the designated loopback port", async () => {
  const config = await resolveConfig({}, "serve");
  assert.equal(config.server.strictPort, true);
  assert.equal(config.server.host, "127.0.0.1");
  assert.equal(config.server.port, 3000);
  assert.equal(config.server.cors, false);
  const allowed = file => isFileLoadingAllowed(config,
    normalizePath(fileURLToPath(new URL("../" + file, import.meta.url))));
  assert.equal(allowed("app/page.tsx"), true);
  for (const file of [
    ".data/catalog.sqlite3", ".data/uploads/example.wav", ".tools/node.exe", ".venv/pyvenv.cfg",
    "work/example.wav", "backend/app.py", "app/.data/sample.wav", "app/.env",
    "app/.env.local", "app/.git/config", "app/.npmrc", "app/server.key", "app/test.log",
  ]) assert.equal(allowed(file), false, file);
});

test("launcher defers HTTP until a local socket is listening", { skip: process.platform !== "win32" }, () => {
  const helper = fileURLToPath(new URL("../desktop/readiness.ps1", import.meta.url)).replaceAll("'", "''");
  const script = `
$ErrorActionPreference = 'Stop'
. '${helper}'
$listener = [Net.Sockets.TcpListener]::new([Net.IPAddress]::Loopback, 0)
try {
    $listener.Server.Bind($listener.LocalEndpoint)
    $port = $listener.Server.LocalEndPoint.Port
    if (Test-ResonantApiListening $port) { throw 'Probe accepted a closed port' }
    $listener.Server.Listen(1)
    if (-not (Test-ResonantApiListening $port)) { throw 'Failed to detect listening socket' }
} finally {
    $listener.Stop()
}
`;
  const result = spawnSync("powershell.exe", ["-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-Command", script],
    { encoding: "utf8", windowsHide: true, timeout: 10000 });
  assert.equal(result.status, 0, result.stderr || result.stdout);
});

test("launcher rejects foreign, legacy, and exited services on both reserved ports", { skip: process.platform !== "win32" }, () => {
  const helper = fileURLToPath(new URL("../desktop/readiness.ps1", import.meta.url)).replaceAll("'", "''");
  const script = `
$ErrorActionPreference = 'Stop'
. '${helper}'
function Get-ResonantManagedProcess {
    param($Identity)
    if ($Identity.id -eq 101 -and $global:scenario.api_alive) { return [PSCustomObject]@{Id=101} }
    if ($Identity.id -eq 102 -and $global:scenario.ui_alive) { return [PSCustomObject]@{Id=102} }
    return $null
}
function Invoke-WebRequest {
    param($Uri, [switch]$UseBasicParsing, $TimeoutSec)
    $api = $Uri.Contains(':8765/')
    $service = if ($api) { 'resonant-api' } else { 'resonant-ui' }
    if ($global:scenario.wrong_service) { $service='another-app' }
    $token = if ($api) { $global:scenario.api_token } else { $global:scenario.ui_token }
    $protocol = if ($global:scenario.wrong_protocol) { 2 } else { 1 }
    $content = @{ service=$service; protocol=$protocol } | ConvertTo-Json -Compress
    if (-not $api -and $global:scenario.html) { $content='<html>Unrelated application</html>' }
    if (-not $api -and $global:scenario.exits) { $global:scenario.ui_alive=$false }
    return [PSCustomObject]@{ StatusCode=200; Content=$content; Headers=@{'X-Resonant-Instance'=$token} }
}
$results = @{}
foreach ($name in @('owned','foreign-html','foreign-ui','foreign-api','no-header','wrong-service','wrong-protocol','legacy','exited-api','exited-ui','exit-during-probe')) {
    $global:scenario = @{api_alive=$true;ui_alive=$true;api_token='synthetic-token';ui_token='synthetic-token';html=$false;exits=$false}
    $state = [PSCustomObject]@{api=@{id=101};frontend=@{id=102};launch_token='synthetic-token'}
    switch ($name) {
        'foreign-html' { $global:scenario.html=$true }
        'foreign-ui' { $global:scenario.ui_token='different-instance' }
        'foreign-api' { $global:scenario.api_token='different-instance' }
        'no-header' { $global:scenario.api_token=$null }
        'wrong-service' { $global:scenario.wrong_service=$true }
        'wrong-protocol' { $global:scenario.wrong_protocol=$true }
        'legacy' { $state.launch_token=$null }
        'exited-api' { $global:scenario.api_alive=$false }
        'exited-ui' { $global:scenario.ui_alive=$false }
        'exit-during-probe' { $global:scenario.exits=$true }
    }
    $results[$name]=Test-ResonantServices $state
}
$results | ConvertTo-Json -Compress
`;
  const result = spawnSync("powershell.exe", ["-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-Command", script], { encoding: "utf8", windowsHide: true });
  assert.equal(result.status, 0, result.stderr);
  const outcomes = JSON.parse(result.stdout);
  assert.equal(outcomes.owned, true);
  for (const [name, accepted] of Object.entries(outcomes)) if (name !== "owned") assert.equal(accepted, false, name);
});
