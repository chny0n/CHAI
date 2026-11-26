# IOP-Compass chain (2026-11-26): wait for the running proposed 5-fold training, then train/evaluate
# Ghorbani et al. and Yoon et al. on the same 5 patient-level folds. Each step is resumable and is
# retried up to 3 times; logs go to iop/logs/ (the watch_progress.sh window follows the newest one).
param([int]$WaitPid = 0)

$Iop = $PSScriptRoot
$Proj = Split-Path -Parent $Iop
$Py = Join-Path $Proj ".venv\Scripts\python.exe"
$LogDir = Join-Path $Iop "logs"
New-Item -ItemType Directory -Force $LogDir | Out-Null
$CLog = Join-Path $LogDir "chain.txt"
function Log($m) { "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] $m" | Out-File -Append -Encoding utf8 $CLog }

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
    Log "$name failed 3 times - continuing"
}

Log "IOP chain started (PID $PID)"
if ($WaitPid -gt 0 -and (Get-Process -Id $WaitPid -ErrorAction SilentlyContinue)) {
    Log "Waiting for PID $WaitPid (proposed 5-fold) ..."
    Wait-Process -Id $WaitPid
}
Step "train_proposed" @('-u', 'iop\train_iop_kfold.py', '--variants', 'proposed', '--num_workers', '0')
Step "eval_proposed" @('-u', 'iop\evaluate_iop_kfold.py', '--variant', 'proposed')
Step "ghorbani" @('-u', 'iop\ghorbani_iop_kfold.py')
Step "eval_ghorbani" @('-u', 'iop\evaluate_iop_kfold.py', '--variant', 'ghorbani')
Step "yoon" @('-u', 'iop\yoon_iop_kfold.py')
Step "eval_yoon" @('-u', 'iop\evaluate_iop_kfold.py', '--variant', 'yoon')
Log "IOP chain finished"
