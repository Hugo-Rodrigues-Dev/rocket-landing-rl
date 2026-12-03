# Overnight chain (step 16): wait for the "observation" campaign, choose the final configuration
# (selection.py config), run the matching finale-<choice> suite, then choose the final model
# (selection.py model). Started by: lancer.ps1 -Finale. Log: runs\finale.log. ASCII only.
param([string]$After = "observation", [int]$Jobs = 4, [int]$Envs = 8)
$repo = (Resolve-Path "$PSScriptRoot\..\..\..\..").Path
Set-Location $repo
$env:PYTHONUTF8 = "1"
$env:MLFLOW_DISABLE_TELEMETRY = "true"
$env:DO_NOT_TRACK = "true"
$log = "runs\finale.log"
function Write-Log($text) { "$(Get-Date -Format s) $text" | Out-File -Append -Encoding utf8 $log }
New-Item -ItemType Directory -Force runs | Out-Null
"debut $(Get-Date -Format s)" | Out-File -Encoding utf8 $log

# 1. wait for the previous campaign (it keeps the PC awake meanwhile)
$previous = "runs\campagne-$After.log"
while (-not ((Test-Path $previous) -and (Select-String -Quiet -Pattern '^fin ' $previous))) { Start-Sleep 60 }
Write-Log "campagne $After terminee"

# 2. final configuration: last line of selection.py config
$lines = & uv run python -m rocket_mathis.experiments.selection config 2>&1 | ForEach-Object { $_.ToString() }
$lines | Out-File -Append -Encoding utf8 $log
$choice = $lines | Where-Object { $_ -match '^(v1|v2|v2-sde|v2-poussee)$' } | Select-Object -Last 1
if (-not $choice) { Write-Log "aucun candidat retenu, arret"; exit 1 }
Write-Log "candidat retenu : $choice"

# 3. the final campaign (campagne.ps1 logs to runs\campagne-finale-<choice>.log)
& "$PSScriptRoot\campagne.ps1" -Suite "finale-$choice" -Jobs $Jobs -Envs $Envs
Write-Log "campagne finale-$choice terminee"

# 4. final model: 500 unseen flights per phase, then the contract
& uv run python -m rocket_mathis.experiments.selection model "finale-$choice" 2>&1 | ForEach-Object { $_.ToString() } | Out-File -Append -Encoding utf8 $log
"fin $(Get-Date -Format s) code $LASTEXITCODE" | Out-File -Append -Encoding utf8 $log
