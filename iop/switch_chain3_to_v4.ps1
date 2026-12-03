# One-shot switcher (2026-11-29): when chain3 v3 logs the end of its lowdata_archctx step, stop chain4 v2
# and chain3 v3 (and the first step v3 started after it), then start chain3 v4 and chain4 v2 behind it.
param([int]$Chain3Pid, [int]$Chain4Pid)
$Iop = $PSScriptRoot
$CLog = Join-Path $Iop "logs\chain.txt"
function Log($m) { "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] $m" | Out-File -Append -Encoding utf8 $CLog }
while (-not (Select-String -Path $CLog -Pattern 'lowdata_archctx (attempt \d exited \(code 0\)|failed 3 times)' -Quiet)) {
    Start-Sleep -Seconds 5
}
foreach ($id in $Chain4Pid, $Chain3Pid) { try { Stop-Process -Id $id -Force -ErrorAction Stop } catch {} }
Start-Sleep -Seconds 2
Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
    Where-Object { $_.CommandLine -match 'robustness_iop|e2e_aihub_iop|timing_iop' } |
    ForEach-Object { try { Stop-Process -Id $_.ProcessId -Force -ErrorAction Stop } catch {} }
Log "switch: chain3 v3 / chain4 v2 stopped after lowdata_archctx; starting chain3 v4 (Yoon flip-swap retraining)"
$c3 = Start-Process powershell -ArgumentList '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', (Join-Path $Iop 'run_iop_chain3_v4.ps1') -WindowStyle Hidden -PassThru
Start-Sleep -Seconds 2
Start-Process powershell -ArgumentList '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', (Join-Path $Iop 'run_iop_chain4_v2.ps1'), '-WaitPid', $c3.Id -WindowStyle Hidden | Out-Null
