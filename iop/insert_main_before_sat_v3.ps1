# v3 (2026-12-02 03:40, user decision "B"): the main model is now relpos + gap term (w = 0.5), run by
# iop/e2e_main_relpos_iop.py (pipeline mainrp_old) and iop/lowdata_relpos_iop.py. Replaces the still-waiting
# v2 (PID $OldPid). chain4 v2 (PID $Chain4Pid) is already suspended and stays suspended until the end.
param([int]$Chain3Pid, [int]$Chain4Pid, [int]$OldPid)
$Iop = $PSScriptRoot
$Proj = Split-Path -Parent $Iop
$Py = Join-Path $Proj ".venv\Scripts\python.exe"
$LogDir = Join-Path $Iop "logs"
$CLog = Join-Path $LogDir "chain.txt"
function Log($m) { "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] $m" | Out-File -Append -Encoding utf8 $CLog }
Add-Type @"
using System; using System.Runtime.InteropServices;
public static class PS7 { [DllImport("ntdll.dll")] public static extern int NtResumeProcess(IntPtr h); }
"@
Stop-Process -Id $OldPid -Force -ErrorAction SilentlyContinue
Log "reorder main v3: insert_main v2 (PID $OldPid) replaced; main model = relpos + gap (w 0.5); waiting for chain3 (PID $Chain3Pid)"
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
$M = 'iop\e2e_main_relpos_iop.py'
Step "e2e_mainrp_old" @('-u', $M, 'iop')
Step "smoke_robust_main" @('-u', $M, 'run', 'robustness_iop', '--pipeline', 'mainrp_old', '--folds', '0', '--limit', '5')
Step "robust_mainrp_old" @('-u', $M, 'run', 'robustness_iop', '--pipeline', 'mainrp_old')
Step "smoke_aihub_main" @('-u', $M, 'run', 'e2e_aihub_iop', '--pipeline', 'mainrp_old', '--folds', '0', '--limit', '20')
Step "aihub_e2e_mainrp_old" @('-u', $M, 'run', 'e2e_aihub_iop', '--pipeline', 'mainrp_old')
Step "timing_rerun" @('-u', $M, 'run', 'timing_iop', '--pipelines', 'proposed', 'ghorbani', 'yoon', 'archctx', 'mainrp_old')
Step "lowdata_relpos" @('-u', 'iop\lowdata_relpos_iop.py')
$c4 = Get-Process -Id $Chain4Pid -ErrorAction SilentlyContinue
if ($c4) { [PS7]::NtResumeProcess($c4.Handle) | Out-Null }
Log "reorder main v3: main model + timing_rerun + lowdata_relpos done; chain4 v2 resumed"
