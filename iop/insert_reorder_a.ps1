# One-shot reorder (2026-11-30 22:00, user decision): run only steps NOT affected by decision A
# (A-1 detector retrain, A-2 main model) and the A-1 retrain itself, and postpone the proposed AIHub e2e.
# chain3 v4 (PID $Chain3Pid) is suspended now; when the running robust_archctx python exits:
#   1. seg_aug_train   : YOLOv8n-seg retrain with default Ultralytics augmentation (yolo_seg_aug_iop_kfold.py)
#   2. aihub_e2e_ghorbani, aihub_e2e_yoon (independent of A)
# then chain3 v4 is STOPPED (its remaining aihub_e2e_proposed_archctx/ghorbani/yoon steps are dropped;
# proposed AIHub e2e will be run later with the decided detector/model), which releases chain4 v2 (SAT),
# which waits on chain3's PID; chain8b timing follows chain4 as before.
param([int]$Chain3Pid)
$Iop = $PSScriptRoot
$Proj = Split-Path -Parent $Iop
$Py = Join-Path $Proj ".venv\Scripts\python.exe"
$LogDir = Join-Path $Iop "logs"
$CLog = Join-Path $LogDir "chain.txt"
function Log($m) { "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] $m" | Out-File -Append -Encoding utf8 $CLog }
Add-Type @"
using System; using System.Runtime.InteropServices;
public static class PS3 { [DllImport("ntdll.dll")] public static extern int NtSuspendProcess(IntPtr h);
                          [DllImport("ntdll.dll")] public static extern int NtResumeProcess(IntPtr h); }
"@
$c3 = Get-Process -Id $Chain3Pid
[PS3]::NtSuspendProcess($c3.Handle) | Out-Null
Log "reorder A: chain3 v4 (PID $Chain3Pid) suspended; waiting for robust_archctx to exit"
while (Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -match 'robustness_iop' }) { Start-Sleep -Seconds 10 }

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
Step "seg_aug_train" @('-u', 'iop\yolo_seg_aug_iop_kfold.py')
Step "aihub_e2e_ghorbani" @('-u', 'iop\e2e_aihub_iop.py', '--pipeline', 'ghorbani')
Step "aihub_e2e_yoon" @('-u', 'iop\e2e_aihub_iop.py', '--pipeline', 'yoon')
Stop-Process -Id $Chain3Pid -Force
Log "reorder A: finished; chain3 v4 stopped (aihub_e2e_proposed_archctx postponed), chain4 v2 released"
