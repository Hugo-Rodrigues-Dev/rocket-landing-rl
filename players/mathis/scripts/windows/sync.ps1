# Uploads offline W&B runs (runs\<run>\wandb\offline-run-*) to the team project, except the runs
# whose name starts with -Exclude (a campaign still running). ASCII only.
param([string]$Exclude = "")
$repo = (Resolve-Path "$PSScriptRoot\..\..\..\..").Path
Set-Location $repo
$env:PYTHONUTF8 = "1"
$dirs = Get-ChildItem runs -Directory | Where-Object { -not $Exclude -or $_.Name -notlike "$Exclude*" } |
  ForEach-Object { Get-ChildItem (Join-Path $_.FullName 'wandb') -Directory -Filter 'offline-run-*' -ErrorAction SilentlyContinue } |
  ForEach-Object { $_.FullName }
"{0} runs to upload" -f $dirs.Count
if ($dirs.Count) { & uv run wandb sync @dirs 2>&1 | Select-String -Pattern 'Finished syncing|rror' | ForEach-Object { $_.Line } }
