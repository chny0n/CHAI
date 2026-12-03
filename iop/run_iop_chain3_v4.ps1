# IOP-Compass chain, part 3 v4 (2026-11-29): replaces the rest of run_iop_chain3_v3.ps1 after its
# lowdata_archctx step. The first Yoon run used the inherited RandomFlip without swapping FDI labels
# (backup: iop/backup_yoon_flipbug_20261129/); Yoon is retrained here with FlipSwapFDI
# (iop/yoon_flipswap_iop_kfold.py) before every step that uses the Yoon model.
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

Log "IOP chain3 v4 started (PID $PID)"
if ($WaitPid -gt 0 -and (Get-Process -Id $WaitPid -ErrorAction SilentlyContinue)) {
    Log "Waiting for PID $WaitPid ..."
    Wait-Process -Id $WaitPid
}
Step "yoon_flipswap" @('-u', 'iop\yoon_flipswap_iop_kfold.py')
Step "analyze_e2e" @('-u', 'iop\analyze_e2e_iop.py')
Step "analyze_e2e_archctx" @('-u', 'iop\analyze_e2e_iop.py', '--out', 'e2e_analysis_archctx_yoon.json', '--models',
                             'archctx', 'archctx_hung', 'archctx_raw', 'proposed', 'ghorbani', 'yoon')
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
Log "IOP chain3 v4 finished"
