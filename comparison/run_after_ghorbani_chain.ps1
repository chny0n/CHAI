# Follow-up chain, started after the Ghorbani GroupKFold chain (run_ghorbani_groupkfold_chain.ps1):
#   1. waits for that chain (-WaitPid) to exit
#   2. Ghorbani CV evaluation -> Tables I-III Ghorbani rows (ghorbani/evaluate_groupkfold.py,
#      only if all 10 fold classifiers finished; output ghorbani/results_cv/ghorbani_groupkfold_tables.json)
#   3. Yoon GroupKFold COCO annotations (yoon/prepare_coco_groupkfold.py, done marker coco_dataset_cv/done.txt)
#   4. Yoon speed benchmark (yoon/benchmark_speed.py --all -> yoon/runs_bench/summary.json),
#      after checking that mmcv's compiled ops load at all (Smart App Control blocked them on 2026-11-10)
# Then STOPS: whether/how to train Yoon is decided by the user from the benchmark numbers.
# Progress: comparison/followup_chain.log
param(
    [int]$WaitPid = 0
)

$Comp = $PSScriptRoot
$Proj = Split-Path -Parent $Comp
$Py = Join-Path $Proj ".venv\Scripts\python.exe"
$ChainLog = Join-Path $Comp "followup_chain.log"

function Log($msg) {
    "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] $msg" | Out-File -Append -Encoding utf8 $ChainLog
}

function RunPy($argList, $logPath) {
    $p = Start-Process -FilePath $Py -WorkingDirectory $Proj -WindowStyle Hidden -PassThru -Wait `
        -ArgumentList $argList -RedirectStandardOutput $logPath -RedirectStandardError "$logPath.err"
    return $p.ExitCode
}

Log "Follow-up chain started (chain PID $PID)."
if ($WaitPid -gt 0 -and (Get-Process -Id $WaitPid -ErrorAction SilentlyContinue)) {
    Log "Waiting for Ghorbani chain PID $WaitPid to exit..."
    Wait-Process -Id $WaitPid -ErrorAction SilentlyContinue
    Log "PID $WaitPid exited."
}

# --- 2. Ghorbani CV evaluation
$missing = @(0..9 | Where-Object { -not (Test-Path (Join-Path $Comp "ghorbani\runs_cv\classify_fold$_\classify_history.json")) })
if ($missing.Count -gt 0) {
    Log "Ghorbani folds not finished: $($missing -join ',') - skipping Ghorbani evaluation."
} else {
    $ts = Get-Date -Format 'yyyyMMdd_HHmmss'
    $out = Join-Path $Comp "ghorbani\results_cv\eval_groupkfold_$ts.log"
    New-Item -ItemType Directory -Force (Split-Path $out) | Out-Null
    Log "Ghorbani CV evaluation starting (log: $out)."
    $code = RunPy @('-u', 'comparison/ghorbani/evaluate_groupkfold.py') $out
    Log "Ghorbani CV evaluation exited (code $code)."
}

# --- 3. Yoon COCO annotations for the GroupKFold split
if (-not (Test-Path (Join-Path $Comp "yoon\coco_dataset_cv\done.txt"))) {
    $out = Join-Path $Comp "yoon\prepare_coco_groupkfold_$(Get-Date -Format 'yyyyMMdd_HHmmss').log"
    Log "Yoon COCO (GroupKFold) preparation starting (log: $out)."
    $code = RunPy @('-u', 'comparison/yoon/prepare_coco_groupkfold.py', '--per_fold') $out
    Log "Yoon COCO preparation exited (code $code)."
}
if (-not (Test-Path (Join-Path $Comp "yoon\coco_dataset_cv\done.txt"))) {
    Log "Yoon COCO annotations missing - stopping before the benchmark."
    exit 1
}

# --- 4. Yoon speed benchmark
$check = Join-Path $Comp "yoon\mmcv_check.log"
# Start-Process joins ArgumentList with spaces without quoting, so a "-c <code with spaces>" check
# breaks (2026-11-13: python saw just "import"); pass a single space-free statement instead.
$code = RunPy @('-c', 'import mmcv.ops') $check
if ($code -ne 0) {
    Log "mmcv compiled ops cannot load (code $code, see $check / $check.err - Smart App Control?) - Yoon benchmark NOT run. Stopping."
    exit 1
}
$out = Join-Path $Comp "yoon\benchmark_$(Get-Date -Format 'yyyyMMdd_HHmmss').log"
Log "Yoon speed benchmark starting (log: $out)."
$code = RunPy @('-u', 'comparison/yoon/benchmark_speed.py', '--all') $out
Log "Yoon speed benchmark exited (code $code). Results: comparison/yoon/runs_bench/summary.json. Follow-up chain done - Yoon training awaits the user's decision."
