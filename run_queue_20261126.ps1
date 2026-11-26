# GPU queue (2026-11-26): run the queued experiments one after another, then resume the Yoon CV chain.
# Every step is resumable / skips finished runs, so re-running this script after a crash is safe.
#   1. ours low-data (image_only + proposed, 1/5/10/25%, folds 0-4)    [already running -> waits for WaitPid]
#   2. Ghorbani full-data re-eval (det cache + per-detection probs, folds 0-9)  -> enables B1 on CPU
#   3. Ghorbani low-data (same group subsets, folds 0-4)
#   4. B2 complete-only training: ours proposed + Ghorbani, folds 0-2
#   5. Yoon CV chain from fold 3
# num_workers 0 everywhere: the page-file commit limit cannot hold CUDA + DataLoader workers.
param([int]$WaitPid = 0)

$Proj = $PSScriptRoot
$Py = Join-Path $Proj ".venv\Scripts\python.exe"
$LogDir = Join-Path $Proj "ResNet\results_cv\queue_logs"
New-Item -ItemType Directory -Force $LogDir | Out-Null
$QLog = Join-Path $LogDir "queue.log"
function Log($m) { "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] $m" | Out-File -Append -Encoding utf8 $QLog }

function Step($name, [string[]]$argv) {
    for ($a = 1; $a -le 3; $a++) {
        $ts = Get-Date -Format 'yyyyMMdd_HHmmss'
        $out = Join-Path $LogDir "$name`_$ts.log"
        Log "$name attempt $a starting ($out)"
        $p = Start-Process $Py -ArgumentList $argv -WorkingDirectory $Proj -WindowStyle Hidden -PassThru -Wait `
             -RedirectStandardOutput $out -RedirectStandardError "$out.err"
        Log "$name attempt $a exited (code $($p.ExitCode))"
        if ($p.ExitCode -eq 0) { return }
    }
    Log "$name failed 3 times - continuing with the next step"
}

Log "Queue started (PID $PID)"
if ($WaitPid -gt 0 -and (Get-Process -Id $WaitPid -ErrorAction SilentlyContinue)) {
    Log "Waiting for PID $WaitPid (ours low-data run) ..."
    Wait-Process -Id $WaitPid
}
Step "ours_lowdata" @('-u', 'ResNet\train_chai_lowdata_groupkfold.py', '--num_workers', '0')
Step "ghorbani_full" @('-u', 'comparison\ghorbani\train_eval_variants_groupkfold.py', '--mode', 'full', '--folds', '0', '1', '2', '3', '4', '5', '6', '7', '8', '9', '--num_workers', '0')
Step "ghorbani_lowdata" @('-u', 'comparison\ghorbani\train_eval_variants_groupkfold.py', '--mode', 'lowdata', '--num_workers', '0')
Step "ours_complete" @('-u', 'ResNet\train_chai_lowdata_groupkfold.py', '--complete_only', '--variants', 'proposed', '--folds', '0', '1', '2', '--num_workers', '0')
Step "ghorbani_complete" @('-u', 'comparison\ghorbani\train_eval_variants_groupkfold.py', '--mode', 'complete_only', '--folds', '0', '1', '2', '--num_workers', '0')
Log "Queued experiments done - starting Yoon chain from fold 3"
& (Join-Path $Proj "comparison\yoon\run_yoon_groupkfold_chain.ps1") -StartFold 3
Log "Queue finished"
