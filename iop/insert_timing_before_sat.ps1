# One-shot reorder (2026-12-01, user request "chain8b 시간 재측정을 4로 올리자"): run the timing re-run of
# chain8b BEFORE chain4 v2 (SAT). chain8b (PID $Chain8bPid) is stopped and replaced by this script; chain4 v2
# (PID $Chain4Pid, waiting on chain3) is suspended so that it does not start when insert_reorder_a.ps1 stops
# chain3 (PID $Chain3Pid). After chain3 exits: timing_rerun, then chain4 v2 is resumed.
param([int]$Chain3Pid, [int]$Chain4Pid, [int]$Chain8bPid)
$Iop = $PSScriptRoot
$Proj = Split-Path -Parent $Iop
$Py = Join-Path $Proj ".venv\Scripts\python.exe"
$LogDir = Join-Path $Iop "logs"
$CLog = Join-Path $LogDir "chain.txt"
function Log($m) { "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] $m" | Out-File -Append -Encoding utf8 $CLog }
Add-Type @"
using System; using System.Runtime.InteropServices;
public static class PS4 { [DllImport("ntdll.dll")] public static extern int NtSuspendProcess(IntPtr h);
                          [DllImport("ntdll.dll")] public static extern int NtResumeProcess(IntPtr h); }
"@
$c4 = Get-Process -Id $Chain4Pid
[PS4]::NtSuspendProcess($c4.Handle) | Out-Null
Stop-Process -Id $Chain8bPid -Force -ErrorAction SilentlyContinue
Log "reorder timing: chain8b (PID $Chain8bPid) stopped, chain4 v2 (PID $Chain4Pid) suspended; timing_rerun runs after chain3 (PID $Chain3Pid) exits"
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
Step "timing_rerun" @('-u', 'iop\timing_iop.py', '--pipelines', 'proposed', 'ghorbani', 'yoon', 'archctx')
[PS4]::NtResumeProcess($c4.Handle) | Out-Null
Log "reorder timing: timing_rerun done; chain4 v2 resumed"
