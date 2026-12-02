# Progress of a campaign: steps, curriculum level and last 3 evaluations of each run. ASCII only.
param([Parameter(Mandatory = $true)][string]$Suite)
$repo = (Resolve-Path "$PSScriptRoot\..\..\..\..").Path
Set-Location "$repo\runs"
foreach ($log in Get-ChildItem "campagnes\$Suite\*.log") {
  $text = Get-Content $log.FullName -Raw -Encoding utf8
  $steps = ([regex]::Matches($text, 'total_timesteps\s+\|\s+(\d+)') | Select-Object -Last 1).Groups[1].Value
  $m = [regex]::Matches($text, 'difficult\S+ \S+ ([\d.]+) \(pas')
  $level = if ($m.Count) { $m[$m.Count - 1].Groups[1].Value } else { '-' }
  $evals = [regex]::Matches($text, 'eval/[^|]*\|[^=]*?success_rate\s+\|\s+([\d.]+)')
  $last = ($evals | Select-Object -Last 3 | ForEach-Object { $_.Groups[1].Value }) -join ' '
  $err = if ($text -match 'Traceback') { ' ERREUR' } else { '' }
  "{0,-40} pas {1,8}  niveau {2,4}  eval {3}{4}" -f $log.BaseName, $steps, $level, $last, $err
}
Get-Content "campagne-$Suite.log" -Encoding utf8 -ErrorAction SilentlyContinue | Select-String -Pattern '^\[|fin '
