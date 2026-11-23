# Run the Yoon et al. GroupKFold CV (train_groupkfold.py) fold by fold (StartFold..EndFold), one
# after another - same pattern as ghorbani/run_ghorbani_groupkfold_chain.ps1.
# - A fold counts as finished once runs_cv/fold<k>/done.txt exists (written after the last epoch);
#   finished folds are skipped.
# - A run that exits without it (crash, reboot-kill) is relaunched; train_groupkfold.py resumes
#   from the fold's latest checkpoint by itself. Up to MaxRetries attempts per fold.
# Progress: comparison/yoon/runs_cv/chain.log; each run's output: runs_cv/fold<k>_<timestamp>.log
param(
    [int]$WaitPid = 0,
    [int]$StartFold = 0,
    [int]$EndFold = 9,
    [int]$MaxRetries = 5
)

$Proj = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$Py = Join-Path $Proj ".venv\Scripts\python.exe"
$RunsDir = Join-Path $PSScriptRoot "runs_cv"
$ChainLog = Join-Path $RunsDir "chain.log"
New-Item -ItemType Directory -Force $RunsDir | Out-Null

function Log($msg) {
    "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] $msg" | Out-File -Append -Encoding utf8 $ChainLog
}

Log "Chain started (yoon, folds $StartFold-$EndFold, chain PID $PID)."
if ($WaitPid -gt 0 -and (Get-Process -Id $WaitPid -ErrorAction SilentlyContinue)) {
    Log "Waiting for process PID $WaitPid to exit..."
    Wait-Process -Id $WaitPid -ErrorAction SilentlyContinue
}

for ($fold = $StartFold; $fold -le $EndFold; $fold++) {
    $done = Join-Path $RunsDir "fold$fold\done.txt"
    $attempts = 0
    while (-not (Test-Path $done)) {
        if ($attempts -ge $MaxRetries) {
            Log "Fold $fold still unfinished after $MaxRetries attempts - stopping chain."
            exit 1
        }
        $attempts++
        $ts = Get-Date -Format 'yyyyMMdd_HHmmss'
        $out = Join-Path $RunsDir "fold${fold}_$ts.log"
        Log "Fold $fold attempt $attempts starting (log: $out)."
        $p = Start-Process -FilePath $Py -WorkingDirectory $Proj -WindowStyle Hidden -PassThru -Wait `
            -ArgumentList @('-u', 'comparison/yoon/train_groupkfold.py', '--fold', "$fold") `
            -RedirectStandardOutput $out -RedirectStandardError "$out.err"
        Log "Fold $fold attempt $attempts exited (code $($p.ExitCode))."
    }
    Log "Fold $fold done."
}
Log "All folds $StartFold-$EndFold done."
