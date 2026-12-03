# v4 (2026-12-03 12:00): replaces chain4 v3 (stopped while it was still waiting). Same Q8 SAT steps, new order
# after training (user choice "1"): IOP e2e -> its analysis (Tables I/II) -> timing -> AIHub e2e -> AIHub analysis
# (Table III) -> robustness last (Table IV, one column). The AIHub analysis uses analyze_e2e_aihub_d6_iop.py
# (macro metrics over the six labeled classes, per-fold-model McNemar), as decided for Q5.
# Starts after insert_main_before_sat_v3.ps1 (pass its PID): Q7 low-data first.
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

Log "IOP chain4 v4 started (PID $PID), replaces chain4 v3 (robustness moved last, AIHub analysis six-class)"
if ($WaitPid -gt 0 -and (Get-Process -Id $WaitPid -ErrorAction SilentlyContinue)) {
    Log "chain4 v4: waiting for PID $WaitPid (insert_main v3: Q7) ..."
    Wait-Process -Id $WaitPid
}
$models = @('mainrp_old', 'mainrp_old_w0', 'mainrp_old_hung', 'mainrp_old_raw', 'ghorbani', 'yoon_nms', 'sat_iop')
$aihub = @('aihub_mainrp_old', 'aihub_ghorbani', 'aihub_yoon_nms', 'aihub_sat_iop')
Step "smoke_sat_train" @('-u', 'iop\sat_train_iop_kfold.py', '--folds', '0', '--jaws', 'upper', '--epochs', '2', '--patience', '2')
Step "sat_train" @('-u', 'iop\sat_train_iop_kfold.py')
Step "e2e_sat_iop" @('-u', 'iop\e2e_sat_iop.py', '--retrained')
Step "analyze_e2e_with_sat" (@('-u', 'iop\analyze_e2e_iop.py', '--ref', 'mainrp_old', '--out', 'e2e_analysis_with_sat.json', '--models') + $models)
Step "timing_sat_iop" @('-u', 'iop\timing_iop.py', '--pipelines', 'sat_iop')
Step "aihub_e2e_sat_iop" @('-u', 'iop\e2e_aihub_iop.py', '--pipeline', 'sat_iop')
Step "analyze_aihub_with_sat" (@('-u', 'iop\analyze_e2e_aihub_d6_iop.py', '--ref', 'aihub_mainrp_old', '--out', 'e2e_analysis_aihub_with_sat.json', '--models') + $aihub)
Step "robust_sat_iop" @('-u', 'iop\robustness_iop.py', '--pipeline', 'sat_iop')
Log "IOP chain4 v4 finished (published-weight SAT not run: weights absent, retrained SAT is the paper comparison)"
