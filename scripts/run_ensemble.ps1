# Author: Hoang Nhut Huynh
# (1) Seed ensemble + single-checkpoint variant of the two-branch detector, (2) inference cost.
# No training. Every step is skipped if its output already exists.
#   ensemble3 : runs\g2_2b_ens\fold_k = mean of runs\g2_2b, _s1, _s2 (best.pt + best_div.pt)  → results\hybrid_2b_ens_rel
#   1ck       : runs\g2_2b_1ck[_s<k>]\fold_k = best.pt ONLY (division from the same checkpoint) → results\hybrid_2b_1ck_rel[_s<k>]
#   benchmark : results\BENCHMARK_fold<k>.md
#
#   powershell -ExecutionPolicy Bypass -File scripts\run_ensemble.ps1
#   powershell -ExecutionPolicy Bypass -File scripts\run_ensemble.ps1 -Folds 1 -SkipBenchmark
[CmdletBinding(PositionalBinding = $false)]
param([string]$Folds = "0,1", [string]$Seeds = "0,1,2", [switch]$SkipBenchmark)
$ErrorActionPreference = "Stop"
function ParseList([string]$s) { @($s -split '[,\s]+' | Where-Object { $_ -ne "" } | ForEach-Object { [int]$_ }) }
$FoldList = ParseList $Folds
$SeedList = ParseList $Seeds
Write-Host "folds: $($FoldList -join ', ') | seeds: $($SeedList -join ', ') | benchmark: $(-not $SkipBenchmark)" -ForegroundColor Yellow

function Run([string[]]$cmd) {
    Write-Host ">> python $($cmd -join ' ')" -ForegroundColor Cyan
    & python @cmd
    if ($LASTEXITCODE -ne 0) { throw "failed: python $($cmd -join ' ')" }
}

function Hybrid([int]$fold, [string]$run, [string]$out) {
    if (Test-Path "$out\fold_$fold\summary.json") { Write-Host "skip $out\fold_$fold" -ForegroundColor DarkGray; return }
    Run @("scripts\eval_hybrid.py", "--fold", "$fold", "--nodes", "g2", "--run", $run, "--node-run", $run,
          "--refine", "--merge-mode", "relative", "--out", $out)
}

foreach ($k in $FoldList) {
    # --- seed ensemble ---------------------------------------------------------------------
    $ens = "runs\g2_2b_ens\fold_$k"
    if (-not (Test-Path "$ens\det_report_count.json")) {
        Run @("scripts\eval_detector.py", "--fold", "$k", "--count-mode", "permovie", "--run", $ens,
              "--ensemble", "runs\g2_2b\fold_$k", "runs\g2_2b_s1\fold_$k", "runs\g2_2b_s2\fold_$k")
    }
    Hybrid $k $ens "results\hybrid_2b_ens_rel"

    # --- one checkpoint for nodes AND division -----------------------------------------------
    foreach ($s in $SeedList) {
        $sfx = if ($s -eq 0) { "" } else { "_s$s" }
        $src = "runs\g2_2b$sfx\fold_$k"
        $dst = "runs\g2_2b_1ck$sfx\fold_$k"
        if (-not (Test-Path "$dst\best.pt")) {
            New-Item -ItemType Directory -Force -Path $dst | Out-Null
            Copy-Item "$src\best.pt", "$src\config.json" $dst
        }
        if (-not (Test-Path "$dst\det_report_count.json")) {
            Run @("scripts\eval_detector.py", "--fold", "$k", "--count-mode", "permovie", "--run", $dst)
        }
        Hybrid $k $dst "results\hybrid_2b_1ck_rel$sfx"
    }

    if (-not $SkipBenchmark -and -not (Test-Path "results\BENCHMARK_fold$k.md")) {
        Run @("scripts\benchmark_inference.py", "--fold", "$k", "--movies", "5", "--post")
    }
}
Run @("scripts\collect_results.py")
Run @("scripts\collect_seeds.py")
Run @("scripts\significance.py", "--method", "hybrid_2b_ens_rel", "--baselines", "hybrid_2b_rel", "hybrid_g2ctx0_rel",
      "hybrid_refined_s", "b1_host", "b0_classical")
Run @("scripts\significance.py", "--method", "hybrid_2b_1ck_rel", "--baselines", "hybrid_2b_rel", "hybrid_g2ctx0_rel",
      "b1_host", "b0_classical")
