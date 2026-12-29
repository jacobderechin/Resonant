[CmdletBinding()]
param([Parameter(Mandatory)][string]$SamplePath)

$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
Set-Clipboard -LiteralPath $SamplePath
