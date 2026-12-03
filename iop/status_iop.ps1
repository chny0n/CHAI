# Quick status of the IOP chains. Run from anywhere:  powershell -File iop\status_iop.ps1
$Iop = $PSScriptRoot
Write-Host "=== $(Get-Date -Format 'MM-dd HH:mm') ===" -ForegroundColor Cyan

Write-Host "`n[chain log - last 6]" -ForegroundColor Yellow
Get-Content (Join-Path $Iop "logs\chain.txt") -Tail 6

Write-Host "`n[running chains]" -ForegroundColor Yellow
$ch = Get-CimInstance Win32_Process -Filter "Name='powershell.exe'" | Where-Object { $_.CommandLine -match 'run_iop_chain' }
if ($ch) { $ch | ForEach-Object { "  PID $($_.ProcessId)  " + ($_.CommandLine -replace '.*\\(run_iop_chain\w*\.ps1).*', '$1') } }
else { "  (none running)" }

Write-Host "`n[YOLO-seg folds]" -ForegroundColor Yellow
foreach ($k in 0..4) {
    $rd = Join-Path $Iop "runs_yolo_seg\fold$k"
    $res = Join-Path $Iop "results\yolo_seg_fold$k.json"
    if (Test-Path $res) {
        $j = Get-Content $res | ConvertFrom-Json
        "  fold$k  DONE   test box {0:N3} / mask {1:N3} / jaw {2:P1}" -f $j.box_map50_95, $j.mask_map50_95, $j.jaw_acc_pred_masks
    } elseif (Test-Path (Join-Path $rd "results.csv")) {
        $c = @(Import-Csv (Join-Path $rd "results.csv"))
        $bi = 0; $bv = -1
        foreach ($r in $c) {
            $v = 0.1*[double]$r.'metrics/mAP50(B)' + 0.9*[double]$r.'metrics/mAP50-95(B)' + 0.1*[double]$r.'metrics/mAP50(M)' + 0.9*[double]$r.'metrics/mAP50-95(M)'
            if ($v -gt $bv) { $bv = $v; $bi = [int]$r.epoch }
        }
        $last = $c[-1]
        "  fold$k  RUNNING  epoch $($c.Count) done, best @ $bi (stops at $($bi + 20) if no gain)  last val box {0:N3} / mask {1:N3}" -f [double]$last.'metrics/mAP50-95(B)', [double]$last.'metrics/mAP50-95(M)'
    } elseif (Test-Path $rd) { "  fold$k  STARTING (first epoch)" }
    else { "  fold$k  waiting" }
}

Write-Host "`n[GPU / disk]" -ForegroundColor Yellow
nvidia-smi --query-gpu=utilization.gpu,memory.used,temperature.gpu --format=csv,noheader
"  C: free {0:N1} GB" -f ((Get-PSDrive C).Free / 1GB)
