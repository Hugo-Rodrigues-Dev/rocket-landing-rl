# Registers and starts a scheduled task (S4U logon: it survives the end of the SSH session; the
# campaigns keep the PC awake). ASCII only.
#   lancer.ps1 -Suite phase3-jambes   runs campagne.ps1 for one suite
#   lancer.ps1 -Finale                runs finale.ps1 (waits for "observation", then the final chain)
param([string]$Suite = "", [switch]$Finale)
$repo = (Resolve-Path "$PSScriptRoot\..\..\..\..").Path
if ($Finale) {
    $name = "rocket-finale"
    $arguments = "-NoProfile -ExecutionPolicy Bypass -File `"$PSScriptRoot\finale.ps1`""
    $log = "$repo\runs\finale.log"
} else {
    if (-not $Suite) { throw "-Suite <suite> ou -Finale" }
    $name = "rocket-campagne-$Suite"
    $arguments = "-NoProfile -ExecutionPolicy Bypass -File `"$PSScriptRoot\campagne.ps1`" -Suite $Suite"
    $log = "$repo\runs\campagne-$Suite.log"
}
$action = New-ScheduledTaskAction -Execute "powershell.exe" -Argument $arguments
$settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -ExecutionTimeLimit (New-TimeSpan -Hours 12) -StartWhenAvailable
$principal = New-ScheduledTaskPrincipal -UserId (whoami) -LogonType S4U -RunLevel Limited
Register-ScheduledTask -TaskName $name -Action $action -Settings $settings -Principal $principal -Force | Out-Null
Start-ScheduledTask -TaskName $name
Start-Sleep 30
(Get-ScheduledTask -TaskName $name).State
Get-Content $log -Encoding utf8 -ErrorAction SilentlyContinue
