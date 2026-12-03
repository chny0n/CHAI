# v2 (2026-11-28): analysis model list includes archctx / relpos; otherwise identical to run_iop_chain4.ps1
# IOP-Compass chain, part 4 (2026-11-26): SegmentAnyTooth, queued LAST after run_iop_chain3.ps1 (pass its PID).
# B (user decision): SAT numbering stage RE-TRAINED per fold on IOP (2000 epochs, patience 300) -> e2e ->
# speed -> robustness -> AIHub e2e. A (published weights) runs afterwards only if the signed-license
# weights are in comparison/sat_repo/weight/. Final analysis with every available pipeline.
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

Log "IOP chain4 v2 started (PID $PID)"
if ($WaitPid -gt 0 -and (Get-Process -Id $WaitPid -ErrorAction SilentlyContinue)) {
    Log "Waiting for PID $WaitPid (chain3) ..."
    Wait-Process -Id $WaitPid
}
Step "smoke_sat_train" @('-u', 'iop\sat_train_iop_kfold.py', '--folds', '0', '--jaws', 'upper', '--epochs', '2', '--patience', '2')
Step "sat_train" @('-u', 'iop\sat_train_iop_kfold.py')
Step "e2e_sat_iop" @('-u', 'iop\e2e_sat_iop.py', '--retrained')
Step "timing_sat_iop" @('-u', 'iop\timing_iop.py', '--pipelines', 'sat_iop')
Step "robust_sat_iop" @('-u', 'iop\robustness_iop.py', '--pipeline', 'sat_iop')
Step "aihub_e2e_sat_iop" @('-u', 'iop\e2e_aihub_iop.py', '--pipeline', 'sat_iop')
$models = @('proposed', 'proposed_hung', 'proposed_raw', 'archctx', 'archctx_hung', 'archctx_raw', 'relpos', 'ghorbani', 'yoon', 'sat_iop')
$W = Join-Path $Proj "comparison\sat_repo\weight"
if ((Test-Path (Join-Path $W "segmentanytooth_yolo11_upper.pt")) -and (Test-Path (Join-Path $W "segmentanytooth_yolo11_lower.pt"))) {
    Step "smoke_sat" @('-u', 'iop\e2e_sat_iop.py', '--folds', '0', '--limit', '20')
    Step "e2e_sat" @('-u', 'iop\e2e_sat_iop.py')
    Step "timing_sat" @('-u', 'iop\timing_iop.py', '--pipelines', 'sat')
    Step "robust_sat" @('-u', 'iop\robustness_iop.py', '--pipeline', 'sat')
    Step "aihub_e2e_sat" @('-u', 'iop\e2e_aihub_iop.py', '--pipeline', 'sat')
    $models += 'sat'
} else {
    Log "SAT published weights missing in $W - published-weight SAT steps skipped"
}
Step "analyze_e2e_with_sat" (@('-u', 'iop\analyze_e2e_iop.py', '--out', 'e2e_analysis_with_sat.json', '--models') + $models)
Log "IOP chain4 v2 finished"
