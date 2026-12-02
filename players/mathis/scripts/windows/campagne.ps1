# Runs one campaign suite; started by the scheduled task of lancer.ps1 (independent of the SSH
# session). ASCII only: PowerShell 5.1 reads scripts as ANSI.
param([Parameter(Mandatory = $true)][string]$Suite, [int]$Jobs = 4, [int]$Envs = 8)
$repo = (Resolve-Path "$PSScriptRoot\..\..\..\..").Path
Set-Location $repo
$env:PYTHONUTF8 = "1"
$env:MLFLOW_DISABLE_TELEMETRY = "true"
$env:DO_NOT_TRACK = "true"
$log = "runs\campagne-$Suite.log"
New-Item -ItemType Directory -Force runs | Out-Null
"debut $(Get-Date -Format s)" | Out-File -Encoding utf8 $log
& uv run python -m rocket_mathis.experiments.campaign $Suite --jobs $Jobs --n-envs $Envs 2>&1 | Out-File -Append -Encoding utf8 $log
"fin $(Get-Date -Format s) code $LASTEXITCODE" | Out-File -Append -Encoding utf8 $log
