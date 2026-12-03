# IOP-Compass chain, part 8 (2026-11-30): re-run of the timing step of chain3 v4, which failed on the Yoon
# detector config (test_dataloader None, fixed in e2e_aihub_iop.Yoon 2026-11-30). Runs after chain7.
# Starts when chain.txt logs "IOP chain7 archaug finished" for a run after this script started.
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
$n0 = @(Select-String -Path $CLog -Pattern 'IOP chain7 archaug finished').Count
Log "IOP chain8 timing rerun queued (PID $PID) - waiting for chain7 to finish"
while (@(Select-String -Path $CLog -Pattern 'IOP chain7 archaug finished').Count -le $n0) { Start-Sleep -Seconds 60 }
Step "timing_rerun" @('-u', 'iop\timing_iop.py', '--pipelines', 'proposed', 'ghorbani', 'yoon', 'archctx')
Log "IOP chain8 timing rerun finished"
