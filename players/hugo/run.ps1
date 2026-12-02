$commands = @{
    demo_3d = 'demos.demo_3d'
    train_direct = 'training.train_direct'
    train_landing = 'training.train_landing'
    evaluate_landing = 'training.evaluate_landing'
    watch_ppo = 'ppo.watch_ppo'
    train_mathis = 'training.train_mathis'
    terminal_ppo = 'ppo.terminal_ppo'
    import_wandb = 'training.import_wandb'
}
$module = $args[0]
if (-not $module -or -not $commands.ContainsKey($module)) {
    throw ('Commandes disponibles : ' + (($commands.Keys | Sort-Object) -join ', '))
}
$pythonArgs = @($args | Select-Object -Skip 1)

# Utilise le Python d'origine avec les dépendances de la .venv du dépôt.
$repo = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$venv = Join-Path $repo '.venv'
$homeLine = Get-Content -LiteralPath (Join-Path $venv 'pyvenv.cfg') | Select-String '^home\s*='
$python = Join-Path ($homeLine.Line -replace '^home\s*=\s*', '') 'python.exe'
$previousPythonPath = $env:PYTHONPATH
$pythonPaths = @((Join-Path $PSScriptRoot 'src'), (Join-Path $venv 'Lib\site-packages'))
if ($module -eq 'train_mathis') {
    $pythonPaths += (Join-Path $repo 'players\mathis\src'), (Join-Path $repo 'common\src')
}
$visualDeps = Join-Path $PSScriptRoot 'runs\visual-deps'
if ($module -in @('demo_3d', 'train_direct', 'watch_ppo') -and
    (Test-Path -LiteralPath $visualDeps -PathType Container)) {
    $pythonPaths += $visualDeps
}
if ($previousPythonPath) {
    $pythonPaths += $previousPythonPath
}
$env:PYTHONPATH = $pythonPaths -join ';'
try {
    & $python -m "rocket_hugo.$($commands[$module])" @pythonArgs
    $code = $LASTEXITCODE
} finally {
    $env:PYTHONPATH = $previousPythonPath
}
exit $code
