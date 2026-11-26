# IOP-Compass chain, part 2 (2026-11-26): replaces run_iop_chain.ps1 after the proposed runs so that
# YOLOv8-seg (stage i) runs BEFORE Yoon. Waits for the running Ghorbani process, then
# ghorbani (resume / skip if done) -> eval_ghorbani -> yolo_seg -> yoon -> eval_yoon.
# Each step is resumable and retried up to 3 times; logs go to iop/logs/.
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

Log "IOP chain2 started (PID $PID)"
if ($WaitPid -gt 0 -and (Get-Process -Id $WaitPid -ErrorAction SilentlyContinue)) {
    Log "Waiting for PID $WaitPid (running ghorbani) ..."
    Wait-Process -Id $WaitPid
}
Step "ghorbani" @('-u', 'iop\ghorbani_iop_kfold.py')
Step "eval_ghorbani" @('-u', 'iop\evaluate_iop_kfold.py', '--variant', 'ghorbani')
Step "e2e_ghorbani" @('-u', 'iop\e2e_ghorbani_iop.py')
Step "e2e_ghorbani_vote" @('-u', 'iop\e2e_ghorbani_iop.py', '--jaw', 'vote')
Step "yolo_seg" @('-u', 'iop\yolo_seg_iop_kfold.py')
Step "e2e_proposed" @('-u', 'iop\e2e_proposed_iop.py')
Step "archctx" @('-u', 'iop\train_iop_archctx.py', '--variants', 'relpos', 'archctx')
Step "gtcrop_relpos" @('-u', 'iop\gtcrop_records_iop.py', '--variant', 'relpos')
Step "gtcrop_archctx" @('-u', 'iop\gtcrop_records_iop.py', '--variant', 'archctx')
Step "branch_ablation" @('-u', 'iop\train_iop_kfold.py', '--variants', 'image_only', 'meta_only', '--num_workers', '0')
Step "gtcrop_image_only" @('-u', 'iop\gtcrop_records_iop.py', '--variant', 'image_only')
Step "gtcrop_meta_only" @('-u', 'iop\gtcrop_records_iop.py', '--variant', 'meta_only')
Step "analyze_branch" @('-u', 'iop\analyze_e2e_iop.py', '--out', 'branch_ablation_analysis.json', '--models', 'gtcrop_image_only_raw', 'gtcrop_meta_only_raw', 'gtcrop_proposed_raw', 'gtcrop_image_only', 'gtcrop_meta_only', 'gtcrop_proposed')
Step "aihub_gtcrop" @('-u', 'iop\aihub_gtcrop_iop.py')
Step "analyze_e2e_pre_yoon" @('-u', 'iop\analyze_e2e_iop.py', '--models', 'proposed', 'proposed_hung', 'proposed_raw', 'relpos', 'archctx', 'ghorbani')
Step "yoon" @('-u', 'iop\yoon_iop_kfold.py')
Step "eval_yoon" @('-u', 'iop\evaluate_iop_kfold.py', '--variant', 'yoon')
Step "analyze_e2e" @('-u', 'iop\analyze_e2e_iop.py')
Step "lowdata" @('-u', 'iop\lowdata_iop.py')
Log "IOP chain2 finished"
