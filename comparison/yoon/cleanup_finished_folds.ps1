# Disk-space guard for the Yoon GroupKFold chain (run_yoon_groupkfold_chain.ps1): every
# -IntervalMin minutes, for each fold whose runs_cv/fold<k>/done.txt exists (training finished),
# deletes that fold's epoch_*.pth resume checkpoints (~0.8 GB each, 3 kept per fold). These are
# only for resuming an interrupted fold. best_*.pth (the evaluated model) is never touched, and
# neither is any fold without done.txt. Exits once all 10 folds are done and cleaned.
# Added 2026-11-22: C: had 6.2 GB free, ~2.9 GB accumulating per finished fold.
# Log: comparison/yoon/runs_cv/cleanup.log
param([int]$IntervalMin = 20)

$RunsDir = Join-Path $PSScriptRoot "runs_cv"
$Log = Join-Path $RunsDir "cleanup.log"
function Log($m) { "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] $m" | Out-File -Append -Encoding utf8 $Log }

Log "Cleanup watcher started (PID $PID)."
while ($true) {
    $allDone = $true
    foreach ($k in 0..9) {
        $dir = Join-Path $RunsDir "fold$k"
        if (-not (Test-Path (Join-Path $dir "done.txt"))) { $allDone = $false; continue }
        foreach ($f in @(Get-ChildItem $dir -File -Filter "epoch_*.pth" -ErrorAction SilentlyContinue)) {
            $mb = [int]($f.Length / 1MB)
            Remove-Item $f.FullName -Force -Confirm:$false -ErrorAction SilentlyContinue
            Log "fold${k}: deleted $($f.Name) ($mb MB)"
        }
    }
    if ($allDone) { Log "All 10 folds done and cleaned - exiting."; break }
    Start-Sleep -Seconds ($IntervalMin * 60)
}
