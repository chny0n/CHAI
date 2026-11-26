# IOP-Compass chain, part 3 (2026-11-26): starts after run_iop_chain2.ps1 finishes (pass its PID).
# Extra comparisons that need all three trained pipelines: smoke tests -> speed/cost -> robustness
# (item 4) -> AIHub end-to-end (Table III; yoon last, slowest). Same Step/retry/log convention as chain2.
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

Log "IOP chain3 started (PID $PID)"
if ($WaitPid -gt 0 -and (Get-Process -Id $WaitPid -ErrorAction SilentlyContinue)) {
    Log "Waiting for PID $WaitPid (chain2) ..."
    Wait-Process -Id $WaitPid
}
foreach ($p in 'proposed', 'ghorbani', 'yoon') {
    Step "smoke_robust_$p" @('-u', 'iop\robustness_iop.py', '--pipeline', $p, '--folds', '0', '--limit', '3', '--perts', 'clean', 'noise')
    Step "smoke_aihub_$p" @('-u', 'iop\e2e_aihub_iop.py', '--pipeline', $p, '--folds', '0', '--limit', '20')
}
Step "timing" @('-u', 'iop\timing_iop.py')
foreach ($p in 'proposed', 'ghorbani', 'yoon') {
    Step "robust_$p" @('-u', 'iop\robustness_iop.py', '--pipeline', $p)
}
foreach ($p in 'proposed', 'ghorbani', 'yoon') {
    Step "aihub_e2e_$p" @('-u', 'iop\e2e_aihub_iop.py', '--pipeline', $p)
}
Log "IOP chain3 finished"
