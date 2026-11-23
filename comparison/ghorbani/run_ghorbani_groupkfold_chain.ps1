# Run Ghorbani's Stage 2 classifier GroupKFold CV (train_classify_groupkfold.py) fold by fold
# (StartFold..EndFold), one after another - same pattern as ResNet/run_groupkfold_chain.ps1.
# - Optionally waits for an already-running process (-WaitPid, e.g. the image_only chain) to exit.
# - If -RunAblationEval is set, first runs ResNet/evaluate_chai_branch_ablation_groupkfold.py --reuse
#   (tab:branch_ablation scoring needs the GPU once image_only training is over).
# - Unless -SkipDetector, then trains the shared Stage 1 detector once on the pool
#   (train_detect_pool.py, done marker runs_cv/detect_pool/done.txt, retried with --resume).
# - A fold counts as finished once runs_cv/classify_fold<k>/classify_history.json exists (written
#   only after all epochs); finished folds are skipped.
# - A run that exits without it (crash) is relaunched with --resume, up to MaxRetries times.
# Progress is appended to comparison/ghorbani/runs_cv/chain.log; each run's stdout/stderr goes to
# runs_cv/classify_fold<k>_<timestamp>.log / .err.log.
param(
    [int]$WaitPid = 0,
    [int]$StartFold = 0,
    [int]$EndFold = 9,
    [int]$NumWorkers = 2,
    [int]$MaxRetries = 5,
    [switch]$RunAblationEval,
    [switch]$SkipDetector
)

$Proj = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$Py = Join-Path $Proj ".venv\Scripts\python.exe"
$RunsDir = Join-Path $PSScriptRoot "runs_cv"
$ChainLog = Join-Path $RunsDir "chain.log"
New-Item -ItemType Directory -Force $RunsDir | Out-Null

function Log($msg) {
    "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] $msg" | Out-File -Append -Encoding utf8 $ChainLog
}

Log "Chain started (ghorbani classifier, folds $StartFold-$EndFold, num_workers=$NumWorkers, chain PID $PID)."

if ($WaitPid -gt 0 -and (Get-Process -Id $WaitPid -ErrorAction SilentlyContinue)) {
    Log "Waiting for process PID $WaitPid to exit..."
    Wait-Process -Id $WaitPid -ErrorAction SilentlyContinue
    Log "PID $WaitPid exited."
}

if ($RunAblationEval) {
    $ts = Get-Date -Format 'yyyyMMdd_HHmmss'
    $out = Join-Path $Proj "ResNet\results_cv\eval_branch_ablation_$ts.log"
    Log "Branch-ablation eval starting (log: $out)."
    $p = Start-Process -FilePath $Py -WorkingDirectory $Proj -WindowStyle Hidden -PassThru -Wait `
        -ArgumentList @('-u', 'ResNet/evaluate_chai_branch_ablation_groupkfold.py', '--reuse') `
        -RedirectStandardOutput $out -RedirectStandardError "$out.err"
    Log "Branch-ablation eval exited (code $($p.ExitCode))."
}

if (-not $SkipDetector) {
    $doneDet = Join-Path $RunsDir "detect_pool\done.txt"
    $attempts = 0
    while (-not (Test-Path $doneDet)) {
        if ($attempts -ge $MaxRetries) {
            Log "Pool detector still unfinished after $MaxRetries attempts - stopping chain."
            exit 1
        }
        $attempts++
        $ts = Get-Date -Format 'yyyyMMdd_HHmmss'
        $out = Join-Path $RunsDir "detect_pool_$ts.log"
        Log "Pool detector attempt $attempts starting (log: $out)."
        $p = Start-Process -FilePath $Py -WorkingDirectory $Proj -WindowStyle Hidden -PassThru -Wait `
            -ArgumentList @('-u', 'comparison/ghorbani/train_detect_pool.py', '--resume') `
            -RedirectStandardOutput $out -RedirectStandardError "$out.err"
        Log "Pool detector attempt $attempts exited (code $($p.ExitCode))."
    }
    Log "Pool detector done."
}

for ($fold = $StartFold; $fold -le $EndFold; $fold++) {
    $doneJson = Join-Path $RunsDir "classify_fold$fold\classify_history.json"
    $attempts = 0
    while (-not (Test-Path $doneJson)) {
        if ($attempts -ge $MaxRetries) {
            Log "Fold $fold still unfinished after $MaxRetries attempts - stopping chain."
            exit 1
        }
        $attempts++
        $ts = Get-Date -Format 'yyyyMMdd_HHmmss'
        $out = Join-Path $RunsDir "classify_fold${fold}_$ts.log"
        $err = Join-Path $RunsDir "classify_fold${fold}_$ts.err.log"
        Log "Fold $fold attempt $attempts starting (log: $out)."
        $p = Start-Process -FilePath $Py -WorkingDirectory $Proj -WindowStyle Hidden -PassThru -Wait `
            -ArgumentList @('-u', 'comparison/ghorbani/train_classify_groupkfold.py', '--fold', "$fold", '--resume', '--num_workers', "$NumWorkers") `
            -RedirectStandardOutput $out -RedirectStandardError $err
        Log "Fold $fold attempt $attempts exited (code $($p.ExitCode))."
    }
    Log "Fold $fold done."
}

Log "All folds $StartFold-$EndFold done."
