# v3 (2026-12-02 21:30): replaces the suspended chain4 v2. SAT steps unchanged (Q8); only the final analyses
# now use the decided paper set: main model mainrp_old (relpos + gap, w 0.5) as the paired-test reference,
# Ghorbani, Yoon with class-agnostic NMS (yoon_nms), SAT re-trained per fold (sat_iop) and, if its signed-license
# weights exist, SAT with published weights (sat). Adds the AIHub Table III analysis (analyze_e2e_aihub_iop.py).
# Starts after insert_main_before_sat_v3.ps1 (pass its PID): Q4 robust, Q5 AIHub, Q6 timing, Q7 low-data first.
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

Log "IOP chain4 v3 started (PID $PID), replaces chain4 v2"
if ($WaitPid -gt 0 -and (Get-Process -Id $WaitPid -ErrorAction SilentlyContinue)) {
    Log "chain4 v3: waiting for PID $WaitPid (insert_main v3: Q4-Q7) ..."
    Wait-Process -Id $WaitPid
}
Step "smoke_sat_train" @('-u', 'iop\sat_train_iop_kfold.py', '--folds', '0', '--jaws', 'upper', '--epochs', '2', '--patience', '2')
Step "sat_train" @('-u', 'iop\sat_train_iop_kfold.py')
Step "e2e_sat_iop" @('-u', 'iop\e2e_sat_iop.py', '--retrained')
Step "timing_sat_iop" @('-u', 'iop\timing_iop.py', '--pipelines', 'sat_iop')
Step "robust_sat_iop" @('-u', 'iop\robustness_iop.py', '--pipeline', 'sat_iop')
Step "aihub_e2e_sat_iop" @('-u', 'iop\e2e_aihub_iop.py', '--pipeline', 'sat_iop')
$models = @('mainrp_old', 'mainrp_old_w0', 'mainrp_old_hung', 'mainrp_old_raw', 'ghorbani', 'yoon_nms', 'sat_iop')
$aihub = @('aihub_mainrp_old', 'aihub_ghorbani', 'aihub_yoon_nms', 'aihub_sat_iop')
$W = Join-Path $Proj "comparison\sat_repo\weight"
if ((Test-Path (Join-Path $W "segmentanytooth_yolo11_upper.pt")) -and (Test-Path (Join-Path $W "segmentanytooth_yolo11_lower.pt"))) {
    Step "smoke_sat" @('-u', 'iop\e2e_sat_iop.py', '--folds', '0', '--limit', '20')
    Step "e2e_sat" @('-u', 'iop\e2e_sat_iop.py')
    Step "timing_sat" @('-u', 'iop\timing_iop.py', '--pipelines', 'sat')
    Step "robust_sat" @('-u', 'iop\robustness_iop.py', '--pipeline', 'sat')
    Step "aihub_e2e_sat" @('-u', 'iop\e2e_aihub_iop.py', '--pipeline', 'sat')
    $models += 'sat'; $aihub += 'aihub_sat'
} else {
    Log "SAT published weights missing in $W - published-weight SAT steps skipped"
}
Step "analyze_e2e_with_sat" (@('-u', 'iop\analyze_e2e_iop.py', '--ref', 'mainrp_old', '--out', 'e2e_analysis_with_sat.json', '--models') + $models)
Step "analyze_aihub_with_sat" (@('-u', 'iop\analyze_e2e_aihub_iop.py', '--ref', 'aihub_mainrp_old', '--out', 'e2e_analysis_aihub_with_sat.json', '--models') + $aihub)
Log "IOP chain4 v3 finished"
