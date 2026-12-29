function Get-ResonantState {
    param([string]$StatePath)
    try { return Get-Content -Raw -LiteralPath $StatePath -ErrorAction Stop | ConvertFrom-Json } catch { return $null }
}

function Test-ResonantApiListening {
    param([int]$Port = 8765)
    $client = $null
    try {
        $client = [Net.Sockets.TcpClient]::new()
        return $client.ConnectAsync([Net.IPAddress]::Loopback, $Port).Wait(100)
    } catch {
        return $false
    } finally {
        if ($client) { $client.Dispose() }
    }
}

function Test-ResonantEndpoint {
    param([string]$Uri, [string]$Service, [string]$InstanceToken)
    if (-not $InstanceToken) { return $false }
    try {
        $response = Invoke-WebRequest -Uri $Uri -UseBasicParsing -TimeoutSec 1
        if ($response.StatusCode -ne 200 -or [string]$response.Headers['X-Resonant-Instance'] -cne $InstanceToken) {
            return $false
        }
        $payload = $response.Content | ConvertFrom-Json
        return $payload.service -ceq $Service -and $payload.protocol -eq 1
    } catch {
        return $false
    }
}

function Test-ResonantServices {
    param($State)
    if (-not $State -or -not $State.launch_token) { return $false }
    if (-not (Get-ResonantManagedProcess $State.api) -or -not (Get-ResonantManagedProcess $State.frontend)) { return $false }
    if (-not (Test-ResonantEndpoint 'http://127.0.0.1:8765/api/instance' 'resonant-api' $State.launch_token)) { return $false }
    if (-not (Test-ResonantEndpoint 'http://127.0.0.1:3000/__resonant/instance' 'resonant-ui' $State.launch_token)) { return $false }
    return [bool](Get-ResonantManagedProcess $State.api) -and [bool](Get-ResonantManagedProcess $State.frontend)
}
