[CmdletBinding()]
param(
    [ValidateSet("all", "api", "frontend", "startup")]
    [string]$Service = "all",
    [int]$Tail = 80,
    [switch]$Follow
)

$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$logDir = Join-Path $projectRoot ".data\logs"

$paths = switch ($Service) {
    "startup" {
        Join-Path $logDir "startup.log"
    }
    "api" {
        @(
            (Join-Path $logDir "api.log"),
            (Join-Path $logDir "api-error.log")
        )
    }
    "frontend" {
        @(
            (Join-Path $logDir "frontend.log"),
            (Join-Path $logDir "frontend-error.log")
        )
    }
    default {
        @(
            (Join-Path $logDir "startup.log"),
            (Join-Path $logDir "api.log"),
            (Join-Path $logDir "api-error.log"),
            (Join-Path $logDir "frontend.log"),
            (Join-Path $logDir "frontend-error.log")
        )
    }
}

$existing = @($paths | Where-Object { Test-Path -LiteralPath $_ })
if (-not $existing.Count) {
    Write-Host "No Resonant logs exist yet. Run .\start.ps1 first."
    exit 0
}

if ($Follow) {
    Get-Content -LiteralPath $existing -Tail $Tail -Wait
} else {
    Get-Content -LiteralPath $existing -Tail $Tail
}
