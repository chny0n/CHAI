# IOP-Compass chain, part 7 (2026-11-30): archaug = archctx + position-balanced missing-tooth augmentation
# (train_iop_archaug.py: 5-fold training + GT-crop test + IOP e2e), AIHub GT-crop test, paired analyses vs archctx.
# Starts when chain.txt logs "IOP chain6 gappair finished" for a run after this script started.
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

$n0 = @(Select-String -Path $CLog -Pattern 'IOP chain6 gappair finished').Count
Log "IOP chain7 archaug queued (PID $PID) - waiting for chain6 to finish"
while (@(Select-String -Path $CLog -Pattern 'IOP chain6 gappair finished').Count -le $n0) { Start-Sleep -Seconds 60 }
Step "archaug_train" @('-u', 'iop\train_iop_archaug.py')
Step "aihub_gtcrop_archaug" @('-u', 'iop\aihub_gtcrop_archaug_iop.py', '--variant', 'archaug')
Step "analyze_e2e_archaug" @('-u', 'iop\analyze_e2e_iop.py', '--models', 'archaug', 'archctx', 'proposed', '--ref', 'archaug', '--out', 'e2e_analysis_archaug.json')
Step "analyze_aihub_gtcrop_archaug" @('-u', 'iop\analyze_e2e_iop.py', '--models', 'aihub_gtcrop_archaug', 'aihub_gtcrop_archctx', 'aihub_gtcrop_proposed', '--ref', 'aihub_gtcrop_archaug', '--out', 'aihub_gtcrop_archaug_analysis.json')
Log "IOP chain7 archaug finished"
