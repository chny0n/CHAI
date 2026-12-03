# IOP-Compass chain, part 3 v3 (2026-11-29: = v2 + the Yoon steps that failed in chain2 at evaluation, re-run first after the fix)
# v2 (2026-11-28: archctx added, chosen on validation; replaces run_iop_chain3.ps1)
# Original header (2026-11-26): starts after run_iop_chain2.ps1 finishes (pass its PID).
# Extra comparisons that need all three trained pipelines: smoke tests -> speed/cost -> robustness
# (item 4) -> AIHub end-to-end (Table III; yoon last, slowest). Same Step/retry/log convention as chain2.
# v2 additions: AIHub GT-crop + low-data for archctx first; archctx in smoke/timing/robustness; the AIHub
# end-to-end pass runs YOLO-seg once for both numbering models (pipeline proposed_archctx).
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

Log "IOP chain3 v3 started (PID $PID)"
if ($WaitPid -gt 0 -and (Get-Process -Id $WaitPid -ErrorAction SilentlyContinue)) {
    Log "Waiting for PID $WaitPid (chain2) ..."
    Wait-Process -Id $WaitPid
}
Step "yoon" @('-u', 'iop\yoon_iop_kfold.py')
Step "eval_yoon" @('-u', 'iop\evaluate_iop_kfold.py', '--variant', 'yoon')
Step "analyze_e2e" @('-u', 'iop\analyze_e2e_iop.py')
Step "aihub_gtcrop_archctx" @('-u', 'iop\aihub_gtcrop_archctx_iop.py', '--variant', 'archctx')
Step "lowdata_archctx" @('-u', 'iop\lowdata_archctx_iop.py')
foreach ($p in 'proposed', 'ghorbani', 'yoon', 'archctx') {
    Step "smoke_robust_$p" @('-u', 'iop\robustness_iop.py', '--pipeline', $p, '--folds', '0', '--limit', '3', '--perts', 'clean', 'noise')
}
foreach ($p in 'proposed_archctx', 'ghorbani', 'yoon') {
    Step "smoke_aihub_$p" @('-u', 'iop\e2e_aihub_iop.py', '--pipeline', $p, '--folds', '0', '--limit', '20')
}
Step "timing" @('-u', 'iop\timing_iop.py', '--pipelines', 'proposed', 'ghorbani', 'yoon', 'archctx')
foreach ($p in 'proposed', 'ghorbani', 'yoon', 'archctx') {
    Step "robust_$p" @('-u', 'iop\robustness_iop.py', '--pipeline', $p)
}
foreach ($p in 'proposed_archctx', 'ghorbani', 'yoon') {
    Step "aihub_e2e_$p" @('-u', 'iop\e2e_aihub_iop.py', '--pipeline', $p)
}
Log "IOP chain3 v3 finished"
