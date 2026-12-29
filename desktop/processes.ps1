function Get-ResonantProcessIdentity {
    param([int]$ProcessId, $Process)
    try {
        if (-not $Process) { $Process = Get-Process -Id $ProcessId -ErrorAction Stop }
        return @{
            id = $Process.Id
            started_at_ticks = $Process.StartTime.ToUniversalTime().Ticks.ToString()
        }
    } catch {
        return $null
    }
}

function Get-ResonantManagedProcess {
    param($Identity)
    if (-not $Identity -or -not $Identity.id -or -not $Identity.started_at_ticks) {
        return $null
    }
    try {
        $process = Get-Process -Id ([int]$Identity.id) -ErrorAction Stop
        if ($process.StartTime.ToUniversalTime().Ticks.ToString() -ceq [string]$Identity.started_at_ticks) {
            return $process
        }
    } catch {
        return $null
    }
    return $null
}
