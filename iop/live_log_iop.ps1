# Live view of whatever chain step is running: follows the newest step log in iop\logs and
# switches automatically when the next step starts. Read-only; closing it does not affect training.
$Logs = Join-Path $PSScriptRoot "logs"
[Console]::OutputEncoding = [Text.Encoding]::UTF8
$cur = $null; $pos = 0
while ($true) {
    $new = Get-ChildItem $Logs -Filter "*.log" | Where-Object { $_.Name -ne "chain.txt" } |
           Sort-Object LastWriteTime | Select-Object -Last 1
    if ($new -and $new.FullName -ne $cur) {
        $cur = $new.FullName; $pos = 0; $script:errShown = $false
        $host.UI.RawUI.WindowTitle = "IOP live log - $($new.BaseName)"
        Write-Host "`n===== $(Get-Date -Format 'HH:mm:ss')  now following $($new.Name) =====`n" -ForegroundColor Cyan
        $lines = @(Get-Content -Encoding UTF8 $cur)
        $pos = $lines.Count
        $lines | Select-Object -Last 20
    } elseif ($cur) {
        $lines = @(Get-Content -Encoding UTF8 $cur)
        if ($lines.Count -gt $pos) { $lines[$pos..($lines.Count - 1)]; $pos = $lines.Count }
        $err = "$cur.err"
        if ((Test-Path $err) -and (Get-Item $err).Length -gt 0 -and -not $script:errShown) {
            Write-Host "[stderr has output: $err]" -ForegroundColor Red; $script:errShown = $true
        }
    }
    Start-Sleep 3
}
