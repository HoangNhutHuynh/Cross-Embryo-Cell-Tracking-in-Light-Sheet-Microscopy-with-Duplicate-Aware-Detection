# Author: Hoang Nhut Huynh
# Seeds for the main table: G2 3-frame (division) + G2 ctx0 (nodes) + hybrids
#   hybrid_g2ctx0_rel   count ratio from eval_detector (G2 without merging)
#   hybrid_g2ctx0_relr  count ratio tuned on VAL inside the hybrid (--ratios 1.0 1.1 1.2 1.3)
# Seed 0 = runs\g2_det, runs\g2_ctx0 (no suffix); seed k > 0 = runs\g2_det_s<k>, ...
# Every step is skipped if its output already exists, so the script can be re-run after Ctrl+C
# (an interrupted training is resumed with --resume).
#
#   powershell -ExecutionPolicy Bypass -File scripts\run_seeds.ps1
#   powershell -ExecutionPolicy Bypass -File scripts\run_seeds.ps1 -Seeds 1 -Folds 0
#   powershell -ExecutionPolicy Bypass -File scripts\run_seeds.ps1 -TwoBranch -Seeds 0      # decoupled detector
#     -TwoBranch: ONE network (runs\g2_2b[_s<k>]) gives nodes AND division probs → results\hybrid_2b_rel[_s<k>]
#       + hybrid_2b_abs (absolute score threshold τ tuned on VAL, no count model)
#       + hybrid_2b_oracle (ratio · TRUE node count — analysis only, never a reported method)
#   Lists: -Seeds 1,2  or  -Seeds "1 2"  (NOT "-Seeds 1 2": the 2 would be taken as another argument)
[CmdletBinding(PositionalBinding = $false)]
param([string]$Seeds = "0,1,2", [string]$Folds = "0,1", [switch]$TwoBranch)
$ErrorActionPreference = "Stop"
function ParseList([string]$s) { @($s -split '[,\s]+' | Where-Object { $_ -ne "" } | ForEach-Object { [int]$_ }) }
$SeedList = ParseList $Seeds
$FoldList = ParseList $Folds
Write-Host "seeds: $($SeedList -join ', ') | folds: $($FoldList -join ', ') | two-branch: $TwoBranch" -ForegroundColor Yellow

function Run([string[]]$cmd) {
    Write-Host ">> python $($cmd -join ' ')" -ForegroundColor Cyan
    & python @cmd
    if ($LASTEXITCODE -ne 0) { throw "failed: python $($cmd -join ' ')" }
}

function Train([int]$fold, [int]$seed, [int]$context, [string]$out, [string[]]$extra = @()) {
    $run = "$out\fold_$fold"
    $log = "$run\train_log.csv"
    if ((Test-Path $log) -and ((Import-Csv $log | Measure-Object).Count -ge 40) -and (Test-Path "$run\best.pt")) {
        Write-Host "skip training $run (done)" -ForegroundColor DarkGray; return
    }
    $args_ = @("scripts\train_detector.py", "--fold", "$fold", "--seed", "$seed", "--context", "$context", "--out", $out) + $extra
    if (Test-Path "$run\last.pt") { $args_ += "--resume" }
    Run $args_
}

function EvalDet([int]$fold, [string]$out) {
    if (Test-Path "$out\fold_$fold\det_report_count.json") {
        Write-Host "skip eval_detector $out\fold_$fold" -ForegroundColor DarkGray; return
    }
    Run @("scripts\eval_detector.py", "--fold", "$fold", "--run", "$out\fold_$fold", "--count-mode", "permovie")
}

function Hybrid([int]$fold, [string]$sfx, [string]$name, [string[]]$extra, [string]$divRun = "g2_det",
                [string]$nodeRun = "g2_ctx0") {
    $out = "results\$name$sfx"
    if (Test-Path "$out\fold_$fold\summary.json") { Write-Host "skip $out\fold_$fold" -ForegroundColor DarkGray; return }
    Run (@("scripts\eval_hybrid.py", "--fold", "$fold", "--nodes", "g2", "--run", "runs\$divRun$sfx\fold_$fold",
           "--node-run", "runs\$nodeRun$sfx\fold_$fold", "--refine", "--merge-mode", "relative", "--out", $out) + $extra)
}

foreach ($s in $SeedList) {
    $sfx = if ($s -eq 0) { "" } else { "_s$s" }
    if ($TwoBranch) {
        foreach ($k in $FoldList) {
            Train $k $s 1 "runs\g2_2b$sfx" @("--arch", "twobranch")
            EvalDet $k "runs\g2_2b$sfx"
            Hybrid $k $sfx "hybrid_2b_rel" @() "g2_2b" "g2_2b"
            Hybrid $k $sfx "hybrid_2b_abs" @("--count-source", "abs") "g2_2b" "g2_2b"
            Hybrid $k $sfx "hybrid_2b_oracle" @("--count-source", "oracle") "g2_2b" "g2_2b"   # analysis only
        }
        continue
    }
    foreach ($k in $FoldList) {
        Train $k $s 1 "runs\g2_det$sfx"
        EvalDet $k "runs\g2_det$sfx"
        Train $k $s 0 "runs\g2_ctx0$sfx"
        EvalDet $k "runs\g2_ctx0$sfx"
        Hybrid $k $sfx "hybrid_g2ctx0_rel" @()
        Hybrid $k $sfx "hybrid_g2ctx0_relr" @("--ratios", "1.0", "1.1", "1.2", "1.3")
    }
}
Run @("scripts\collect_results.py")
Run @("scripts\collect_seeds.py")
