# IOP-Compass chain, part 6 (2026-11-30): archctx + gap-aware decoder, PAIR TERM ONLY, end to end
# (e2e_gappair_iop.py), then the paired end-to-end analysis against archctx and the comparison pipelines.
# Starts when chain.txt logs "IOP chain5 archgap finished" for a run after this script started.
$Iop = $PSScriptRoot
$Proj = Split-Path -Parent $Iop
$Py = Join-Path $Proj ".venv\Scripts\python.exe"
$LogDir = Join-Path $Iop "logs"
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

$n0 = @(Select-String -Path $CLog -Pattern 'IOP chain5 archgap finished').Count
Log "IOP chain6 gappair queued (PID $PID) - waiting for chain5 to finish"
while (@(Select-String -Path $CLog -Pattern 'IOP chain5 archgap finished').Count -le $n0) { Start-Sleep -Seconds 60 }
Step "e2e_gappair" @('-u', 'iop\e2e_gappair_iop.py')
Step "analyze_e2e_gappair" @('-u', 'iop\analyze_e2e_iop.py', '--models', 'archctx_gap', 'archctx', 'ghorbani', 'yoon', 'sat_iop', '--ref', 'archctx_gap', '--out', 'e2e_analysis_gappair.json')
Log "IOP chain6 gappair finished"
