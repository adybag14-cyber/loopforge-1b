param(
    [int]$Port = 7860,
    [string]$Python = "python"
)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
& $Python -m loopforge --host 127.0.0.1 --port $Port
