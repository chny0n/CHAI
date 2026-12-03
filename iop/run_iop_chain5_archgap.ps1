# IOP-Compass chain, part 5 (2026-11-29, exploratory): archgap numbering model (archctx + explicit
# spacing features) after ALL main experiments. Starts when chain.txt logs "IOP chain4 v2 finished"
# for a run that started after this script (chain4 is restarted by switch_chain3_to_v4.ps1).
# Then: train + GT-crop test + e2e (train_iop_archgap.py), validation/test comparison with and without
# the gap-aware decoder (gap_decoder_iop.py). Selection against archctx on validation only.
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

$n0 = @(Select-String -Path $CLog -Pattern 'IOP chain4 v2 finished').Count
Log "IOP chain5 archgap queued (PID $PID) - waiting for chain4 v2 to finish"
while (@(Select-String -Path $CLog -Pattern 'IOP chain4 v2 finished').Count -le $n0) { Start-Sleep -Seconds 60 }
Step "archgap_train" @('-u', 'iop\train_iop_archgap.py')
Step "gap_decoder_archctx" @('-u', 'iop\gap_decoder_iop.py', '--variant', 'archctx')
Step "gap_decoder_archgap" @('-u', 'iop\gap_decoder_iop.py', '--variant', 'archgap')
Log "IOP chain5 archgap finished"
