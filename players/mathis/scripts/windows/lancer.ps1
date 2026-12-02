# Registers and starts a scheduled task that runs campagne.ps1 for a suite (S4U logon: it survives
# the end of the SSH session; the campaign keeps the PC awake). ASCII only.
#   powershell -ExecutionPolicy Bypass -File players\mathis\scripts\windows\lancer.ps1 -Suite phase3-jambes
param([Parameter(Mandatory = $true)][string]$Suite)
$repo = (Resolve-Path "$PSScriptRoot\..\..\..\..").Path
$name = "rocket-campagne-$Suite"
$arguments = "-NoProfile -ExecutionPolicy Bypass -File `"$PSScriptRoot\campagne.ps1`" -Suite $Suite"
$action = New-ScheduledTaskAction -Execute "powershell.exe" -Argument $arguments
$settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -ExecutionTimeLimit (New-TimeSpan -Hours 12) -StartWhenAvailable
$principal = New-ScheduledTaskPrincipal -UserId (whoami) -LogonType S4U -RunLevel Limited
Register-ScheduledTask -TaskName $name -Action $action -Settings $settings -Principal $principal -Force | Out-Null
Start-ScheduledTask -TaskName $name
Start-Sleep 30
(Get-ScheduledTask -TaskName $name).State
Get-Content "$repo\runs\campagne-$Suite.log" -Encoding utf8 -ErrorAction SilentlyContinue
