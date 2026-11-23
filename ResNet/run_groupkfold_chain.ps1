# Run a GroupKFold training script fold by fold (StartFold..EndFold), one after another.
# Default: the Proposed model (train_chai_groupkfold.py -> ResNet/runs_cv). For a branch-ablation
# variant, pass -Variant image_only|meta_only (train_chai_branch_ablation_groupkfold.py ->
# ResNet/runs_cv_<variant>).
# - Optionally waits for an already-running process (-WaitPid, e.g. a previous chain) to exit first.
# - A fold counts as finished once <runs dir>/fold<k>/metrics_history.png exists (only written
#   after training completes); finished folds are skipped.
# - If a run exits without that file (crash), the same fold is relaunched with --resume,
#   up to MaxRetries times, before the chain gives up.
# Progress is appended to <runs dir>/chain.log; each run's stdout/stderr goes to
# <runs dir>/fold<k>_<timestamp>.log / .err.log.
param(
    [int]$WaitPid = 0,
    [int]$StartFold = 1,
    [int]$EndFold = 9,
    [int]$NumWorkers = 2,
    [int]$MaxRetries = 5,
    [ValidateSet('', 'image_only', 'meta_only')]
    [string]$Variant = ''
)

$Proj = Split-Path -Parent $PSScriptRoot
$Py = Join-Path $Proj ".venv\Scripts\python.exe"
if ($Variant) {
    $TrainArgs = @('-u', 'ResNet/train_chai_branch_ablation_groupkfold.py', '--variant', $Variant)
    $RunsDir = Join-Path $Proj "ResNet\runs_cv_$Variant"
} else {
    $TrainArgs = @('-u', 'ResNet/train_chai_groupkfold.py')
    $RunsDir = Join-Path $Proj "ResNet\runs_cv"
}
$ChainLog = Join-Path $RunsDir "chain.log"
New-Item -ItemType Directory -Force $RunsDir | Out-Null

function Log($msg) {
    "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] $msg" | Out-File -Append -Encoding utf8 $ChainLog
}

$label = if ($Variant) { $Variant } else { 'proposed' }
Log "Chain started ($label, folds $StartFold-$EndFold, num_workers=$NumWorkers, chain PID $PID)."

if ($WaitPid -gt 0 -and (Get-Process -Id $WaitPid -ErrorAction SilentlyContinue)) {
    Log "Waiting for process PID $WaitPid to exit..."
    Wait-Process -Id $WaitPid -ErrorAction SilentlyContinue
    Log "PID $WaitPid exited."
}

for ($fold = $StartFold; $fold -le $EndFold; $fold++) {
    $donePng = Join-Path $RunsDir "fold$fold\metrics_history.png"
    $attempts = 0
    while (-not (Test-Path $donePng)) {
        if ($attempts -ge $MaxRetries) {
            Log "Fold $fold still unfinished after $MaxRetries attempts - stopping chain."
            exit 1
        }
        $attempts++
        $ts = Get-Date -Format 'yyyyMMdd_HHmmss'
        $out = Join-Path $RunsDir "fold${fold}_$ts.log"
        $err = Join-Path $RunsDir "fold${fold}_$ts.err.log"
        Log "Fold $fold attempt $attempts starting (log: $out)."
        $p = Start-Process -FilePath $Py -WorkingDirectory $Proj -WindowStyle Hidden -PassThru -Wait `
            -ArgumentList ($TrainArgs + @('--fold', "$fold", '--resume', '--num_workers', "$NumWorkers")) `
            -RedirectStandardOutput $out -RedirectStandardError $err
        Log "Fold $fold attempt $attempts exited (code $($p.ExitCode))."
    }
    Log "Fold $fold done."
}

Log "All folds $StartFold-$EndFold done."
