# One-shot reorder (2026-12-02 06:50, user decision: Yoon is evaluated with class-agnostic NMS everywhere).
# Replaces insert_reorder_a.ps1 (PID $OldPid) while its current step, aihub_e2e_ghorbani (Q1, python PID $Q1Pid),
# keeps running untouched. After Q1's python exits:
#   Q2  aihub_e2e_yoon_nms  (replaces the planned NMS-less aihub_e2e_yoon)
#   Q9  smoke + IOP e2e yoon_nms, robustness yoon_nms
# then chain3 v4 (PID $Chain3Pid) is stopped exactly as insert_reorder_a.ps1 would have done, which releases
# insert_main_before_sat_v3.ps1 (Q3...Q7) and, after it, chain4 v2 (SAT, Q8).
param([int]$OldPid, [int]$Q1Pid, [int]$Chain3Pid)
$Iop = $PSScriptRoot
$Proj = Split-Path -Parent $Iop
$Py = Join-Path $Proj ".venv\Scripts\python.exe"
$LogDir = Join-Path $Iop "logs"
$CLog = Join-Path $LogDir "chain.txt"
function Log($m) { "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] $m" | Out-File -Append -Encoding utf8 $CLog }
Stop-Process -Id $OldPid -Force -ErrorAction SilentlyContinue
Log "reorder yoon-nms: insert_reorder_a (PID $OldPid) replaced; aihub_e2e_ghorbani (python PID $Q1Pid) keeps running; then Q2 = aihub yoon_nms, Q9 = IOP yoon_nms e2e + robustness"
if (Get-Process -Id $Q1Pid -ErrorAction SilentlyContinue) { Wait-Process -Id $Q1Pid }
$done = (Test-Path (Join-Path $Iop "results\e2e_aihub_ghorbani_fold4.json"))
Log "aihub_e2e_ghorbani attempt 1 exited (code $(if ($done) { 0 } else { 1 }))  [watched by insert_yoon_nms; all five folds written: $done]"

function Step($name, [string[]]$argv) {
    for ($a = 1; $a -le 3; $a++) {
        $out = Join-Path $LogDir ("$name`_" + (Get-Date -Format 'yyyyMMdd_HHmmss') + ".log")
        Log "$name attempt $a starting ($out)"
        $p = Start-Process $Py -ArgumentList $argv -WorkingDirectory $Proj -WindowStyle Hidden -PassThru -Wait `
             -RedirectStandardOutput $out -RedirectStandardError "$out.err"
        Log "$name attempt $a exited (code $($p.ExitCode))"
        if ($p.ExitCode -eq 0) { return }
    }
    Log "$name failed 3 times - continuing"
}
if (-not $done) { Step "aihub_e2e_ghorbani_resume" @('-u', 'iop\e2e_aihub_iop.py', '--pipeline', 'ghorbani') }
$Y = 'iop\yoon_nms_iop.py'
Step "smoke_yoon_nms" @('-u', $Y, 'iop', '--folds', '0', '--limit', '5')
Step "aihub_e2e_yoon_nms" @('-u', $Y, 'run', 'e2e_aihub_iop', '--pipeline', 'yoon_nms')
Step "e2e_yoon_nms" @('-u', $Y, 'iop')
Step "robust_yoon_nms" @('-u', $Y, 'run', 'robustness_iop', '--pipeline', 'yoon_nms')
Stop-Process -Id $Chain3Pid -Force -ErrorAction SilentlyContinue
Log "reorder yoon-nms: finished; chain3 v4 stopped, insert_main v3 (Q3...) released"
