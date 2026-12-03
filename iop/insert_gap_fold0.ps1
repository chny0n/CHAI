# One-shot insertion (2026-11-30, user request): suspend chain3 v3 now so that it does not start its next
# step; when the running aihub_gtcrop_archctx python exits, run the gap-aware decoder v2 (ideas 1-4) on
# fold 0 only: image gap model (GPU), then the decoder with the geometric and with the image pair model;
# then resume chain3 v3, which continues with lowdata_archctx as before.
param([int]$Chain3Pid, [int]$WaitPid, [switch]$AlreadySuspended)
# (2026-11-30 fix: an [int[]] parameter passed via -File arrived as one concatenated number, so the
#  first launch did not wait; now a single PID - the venv launcher, whose child exits with it)
$WaitPids = @($WaitPid)
$Iop = $PSScriptRoot
$Proj = Split-Path -Parent $Iop
$Py = Join-Path $Proj ".venv\Scripts\python.exe"
$LogDir = Join-Path $Iop "logs"
$CLog = Join-Path $LogDir "chain.txt"
function Log($m) { "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] $m" | Out-File -Append -Encoding utf8 $CLog }
Add-Type @"
using System; using System.Runtime.InteropServices;
public static class PS { [DllImport("ntdll.dll")] public static extern int NtSuspendProcess(IntPtr h);
                         [DllImport("ntdll.dll")] public static extern int NtResumeProcess(IntPtr h); }
"@
$c3 = Get-Process -Id $Chain3Pid
if (-not $AlreadySuspended) { [PS]::NtSuspendProcess($c3.Handle) | Out-Null }
Log "insert: chain3 v3 (PID $Chain3Pid) suspended; gap fold-0 run starts after PID $WaitPid exits"
if (-not (Get-Process -Id $WaitPid -ErrorAction SilentlyContinue)) { Log "insert: PID $WaitPid not found - aborting, chain3 resumed"; [PS]::NtResumeProcess($c3.Handle) | Out-Null; exit 1 }
Wait-Process -Id $WaitPid
while (Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -match 'aihub_gtcrop_archctx' }) { Start-Sleep -Seconds 5 }

function Step($name, [string[]]$argv) {
    $out = Join-Path $LogDir ("$name`_" + (Get-Date -Format 'yyyyMMdd_HHmmss') + ".log")
    Log "$name starting ($out)"
    $p = Start-Process $Py -ArgumentList $argv -WorkingDirectory $Proj -WindowStyle Hidden -PassThru -Wait `
         -RedirectStandardOutput $out -RedirectStandardError "$out.err"
    Log "$name exited (code $($p.ExitCode))"
}
Step "gap_image_fold0" @('-u', 'iop\gap_image_iop.py', '--folds', '0')
Step "gap_v2_image_fold0" @('-u', 'iop\gap_decoder_v2_iop.py', '--folds', '0', '--pair-model', 'image')
[PS]::NtResumeProcess($c3.Handle) | Out-Null
Log "insert: gap fold-0 run finished; chain3 v3 resumed"
