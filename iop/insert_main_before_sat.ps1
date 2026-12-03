# One-shot reorder (2026-12-02, user decision A-1 = old detector): run the MAIN model (archgap + gap term,
# detector runs_yolo_seg) BEFORE chain4 v2 (SAT). Replaces insert_timing_before_sat.ps1 (PID $TimingPid, which
# only waits on chain3): chain4 v2 (PID $Chain4Pid) is already suspended by it and stays suspended.
# After chain3 (PID $Chain3Pid) exits: main e2e, robustness, AIHub e2e, then the timing re-run (now incl. main_old),
# then chain4 v2 is resumed.
param([int]$Chain3Pid, [int]$Chain4Pid, [int]$TimingPid)
$Iop = $PSScriptRoot
$Proj = Split-Path -Parent $Iop
$Py = Join-Path $Proj ".venv\Scripts\python.exe"
$LogDir = Join-Path $Iop "logs"
$CLog = Join-Path $LogDir "chain.txt"
function Log($m) { "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] $m" | Out-File -Append -Encoding utf8 $CLog }
Add-Type @"
using System; using System.Runtime.InteropServices;
public static class PS5 { [DllImport("ntdll.dll")] public static extern int NtResumeProcess(IntPtr h); }
"@
Stop-Process -Id $TimingPid -Force -ErrorAction SilentlyContinue
Log "reorder main: insert_timing (PID $TimingPid) replaced; main model + timing run after chain3 (PID $Chain3Pid) exits, chain4 v2 (PID $Chain4Pid) stays suspended until then"
if (Get-Process -Id $Chain3Pid -ErrorAction SilentlyContinue) { Wait-Process -Id $Chain3Pid }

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
$M = 'iop\e2e_main_iop.py'
Step "e2e_main_old" @('-u', $M, 'iop', '--det', 'old')
Step "smoke_robust_main" @('-u', $M, 'run', 'robustness_iop', '--pipeline', 'main_old', '--folds', '0', '--limit', '5')
Step "robust_main_old" @('-u', $M, 'run', 'robustness_iop', '--pipeline', 'main_old')
Step "smoke_aihub_main" @('-u', $M, 'run', 'e2e_aihub_iop', '--pipeline', 'main_old', '--folds', '0', '--limit', '20')
Step "aihub_e2e_main_old" @('-u', $M, 'run', 'e2e_aihub_iop', '--pipeline', 'main_old')
Step "timing_rerun" @('-u', $M, 'run', 'timing_iop', '--pipelines', 'proposed', 'ghorbani', 'yoon', 'archctx', 'main_old')
$c4 = Get-Process -Id $Chain4Pid -ErrorAction SilentlyContinue
if ($c4) { [PS5]::NtResumeProcess($c4.Handle) | Out-Null }
Log "reorder main: main model + timing_rerun done; chain4 v2 resumed"
