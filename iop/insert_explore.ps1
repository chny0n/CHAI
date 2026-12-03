# One-shot insertion (2026-11-30, user request "탐색 실험을 땡기자"): run the exploratory experiments of
# chains 5-7 BEFORE the rest of chain3 v4 (robustness ghorbani/yoon/archctx, AIHub e2e) and chain4 (SAT),
# because their outcome may change the main model. chain3 v4 is suspended now so that it does not start
# its next step; when the running robust_proposed python (PID $WaitPid) exits: gappair (chain6), archaug
# (chain7), archgap (chain5); then chain3 v4 is resumed. The old chain5/6/7/8 waiters are stopped by the
# caller and replaced by run_iop_chain8b_timing.ps1 (timing re-run after chain4).
param([int]$Chain3Pid, [int]$WaitPid)
$Iop = $PSScriptRoot
$Proj = Split-Path -Parent $Iop
$Py = Join-Path $Proj ".venv\Scripts\python.exe"
$LogDir = Join-Path $Iop "logs"
$CLog = Join-Path $LogDir "chain.txt"
function Log($m) { "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] $m" | Out-File -Append -Encoding utf8 $CLog }
Add-Type @"
using System; using System.Runtime.InteropServices;
public static class PS2 { [DllImport("ntdll.dll")] public static extern int NtSuspendProcess(IntPtr h);
                          [DllImport("ntdll.dll")] public static extern int NtResumeProcess(IntPtr h); }
"@
$c3 = Get-Process -Id $Chain3Pid
[PS2]::NtSuspendProcess($c3.Handle) | Out-Null
Log "insert explore: chain3 v4 (PID $Chain3Pid) suspended; exploratory runs start after PID $WaitPid exits"
if (-not (Get-Process -Id $WaitPid -ErrorAction SilentlyContinue)) { Log "insert explore: PID $WaitPid not found - aborting, chain3 resumed"; [PS2]::NtResumeProcess($c3.Handle) | Out-Null; exit 1 }
Wait-Process -Id $WaitPid
while (Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -match 'robustness_iop' }) { Start-Sleep -Seconds 5 }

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
# chain6: archctx + gap pair term, end to end
Step "e2e_gappair" @('-u', 'iop\e2e_gappair_iop.py')
Step "analyze_e2e_gappair" @('-u', 'iop\analyze_e2e_iop.py', '--models', 'archctx_gap', 'archctx', 'ghorbani', 'yoon', '--ref', 'archctx_gap', '--out', 'e2e_analysis_gappair.json')
# chain7: position-balanced missing-tooth augmentation
Step "archaug_train" @('-u', 'iop\train_iop_archaug.py')
Step "aihub_gtcrop_archaug" @('-u', 'iop\aihub_gtcrop_archaug_iop.py', '--variant', 'archaug')
Step "analyze_e2e_archaug" @('-u', 'iop\analyze_e2e_iop.py', '--models', 'archaug', 'archctx', 'proposed', '--ref', 'archaug', '--out', 'e2e_analysis_archaug.json')
Step "analyze_aihub_gtcrop_archaug" @('-u', 'iop\analyze_e2e_iop.py', '--models', 'aihub_gtcrop_archaug', 'aihub_gtcrop_archctx', 'aihub_gtcrop_proposed', '--ref', 'aihub_gtcrop_archaug', '--out', 'aihub_gtcrop_archaug_analysis.json')
# chain5: archgap + gap decoder v1
Step "archgap_train" @('-u', 'iop\train_iop_archgap.py')
Step "gap_decoder_archctx" @('-u', 'iop\gap_decoder_iop.py', '--variant', 'archctx')
Step "gap_decoder_archgap" @('-u', 'iop\gap_decoder_iop.py', '--variant', 'archgap')
[PS2]::NtResumeProcess($c3.Handle) | Out-Null
Log "insert explore: exploratory runs finished; chain3 v4 resumed"
