# Author: Hoang Nhut Huynh
# Absolute-threshold operating point (--count-source abs) for every proposed configuration that still lacks it,
# then the significance tables with hybrid_2b_1ck_ens_abs as the main method. No training: every run reuses the
# saved detections of the existing checkpoints. Every step is skipped if its output already exists.
#   zf  : zebrafish folds 0,1 (3 single checkpoints) and fold 2 (3 single checkpoints + ensemble)  -> results\
#   sm  : size-matched split 3, 3 single checkpoints                                                -> results_sm\
#   ctc : CE and CE4, 3 single checkpoints + ensemble, same threshold grid as DRO                   -> ctc_work\<DS>\results\
#   sig : paired and cluster bootstrap tables, SEEDS.md
#
#   powershell -ExecutionPolicy Bypass -File scripts\run_abs_switch.ps1
#   powershell -ExecutionPolicy Bypass -File scripts\run_abs_switch.ps1 -Steps "ctc,sig"
[CmdletBinding(PositionalBinding = $false)]
param([string]$Steps = "zf,sm,ctc,sig", [string]$Seeds = "0,1,2")
$ErrorActionPreference = "Stop"
$StepList = @($Steps -split '[,\s]+' | Where-Object { $_ -ne "" })
$SeedList = @($Seeds -split '[,\s]+' | Where-Object { $_ -ne "" } | ForEach-Object { [int]$_ })
$Repo = (Resolve-Path "$PSScriptRoot\..").Path
$Root = Split-Path $Repo
Write-Host "steps: $($StepList -join ', ') | seeds: $($SeedList -join ', ')" -ForegroundColor Yellow

function Run([string[]]$cmd) {
    Write-Host ">> python $($cmd -join ' ')" -ForegroundColor Cyan
    & python @cmd
    if ($LASTEXITCODE -ne 0) { throw "failed: python $($cmd -join ' ')" }
}
function S([string]$name) { "$Repo\scripts\$name" }
function Sfx([int]$s) { if ($s -eq 0) { "" } else { "_s$s" } }

# one hybrid evaluation with the absolute score threshold tuned on VAL (nodes and divisions from $run)
function Abs([int]$k, [string]$run, [string]$out, [string[]]$extra) {
    if (-not (Test-Path "$run\det_report_count.json")) { Write-Host "no detections in $run, skipped" -ForegroundColor DarkYellow; return }
    if (Test-Path "$out\fold_$k\summary.json") { Write-Host "skip $out\fold_$k" -ForegroundColor DarkGray; return }
    Run (@((S "eval_hybrid.py"), "--fold", "$k", "--nodes", "g2", "--run", $run, "--node-run", $run,
           "--refine", "--merge-mode", "relative", "--count-source", "abs", "--out", $out) + $extra)
}
function AbsAll([int]$k, [string]$runRoot, [string]$resRoot, [string[]]$extra, [switch]$Ensemble) {
    foreach ($s in $SeedList) {
        $sfx = Sfx $s
        Abs $k "$runRoot\g2_2b_1ck$sfx\fold_$k" "$resRoot\hybrid_2b_1ck_abs$sfx" $extra
    }
    if ($Ensemble) { Abs $k "$runRoot\g2_2b_1ck_ens\fold_$k" "$resRoot\hybrid_2b_1ck_ens_abs" $extra }
}

Push-Location $Repo
try {
    if ($StepList -contains "zf") {
        foreach ($k in 0, 1) { AbsAll $k "runs" "results" @() -Ensemble }
        AbsAll 2 "runs" "results" @("--folds-file", "splits\folds_full.json") -Ensemble
    }
    if ($StepList -contains "sm") {
        AbsAll 3 "runs_sm" "results_sm" @("--folds-file", "splits_sm\folds_full.json") -Ensemble
    }
    if ($StepList -contains "sig") {
        $m = "hybrid_2b_1ck_ens_abs"
        Run @((S "significance.py"), "--method", $m, "--baselines", "b1_host", "b0_classical", "hybrid_refined_s",
              "hybrid_2b_1ck_abs", "hybrid_2b_1ck_ens_rel", "--folds", "0", "1", "--out", "results\SIGNIFICANCE_$m.md")
        foreach ($metric in "edge", "div") {
            Run @((S "significance.py"), "--method", $m, "--baselines", "b0_classical", "--folds", "0", "1",
                  "--metric", $metric, "--out", "results\SIGNIFICANCE_${m}_$metric.md")
        }
        foreach ($metric in "score", "edge", "div") {
            Run @((S "significance_cluster.py"), "--method", $m, "--baselines", "b1_host", "b0_classical",
                  "hybrid_refined_s", "hybrid_2b_1ck_abs", "--metric", $metric)
        }
        Run @((S "significance.py"), "--method", $m, "--baselines", "b1_host", "b0_classical", "hybrid_2b_1ck_abs",
              "--folds", "2", "--out", "results\SIGNIFICANCE_${m}_fold2.md")
        Run @((S "significance.py"), "--results", "results_sm", "--method", $m, "--baselines", "b1_host_ep9",
              "b0_classical", "hybrid_2b_1ck_abs", "hybrid_2b_1ck_ens_rel", "--folds", "3",
              "--out", "results_sm\SIGNIFICANCE_${m}_sm.md")
        Run @((S "collect_seeds.py"))
        Run @((S "collect_seeds.py"), "--results", "results_sm", "--folds", "3")
    }
} finally {
    Pop-Location
}

if ($StepList -contains "ctc") {
    # CE GT is dense, CE4 shares its data and folds; the grid is the one DRO already uses
    $grid = @("--ratios", "0.05", "0.1", "0.15", "0.2", "0.3", "0.4", "0.5")
    foreach ($ds in "CE", "CE4") {
        $work = "$Root\ctc_work\$ds"
        if (-not (Test-Path $work)) { Write-Host "no $work, skipped" -ForegroundColor DarkYellow; continue }
        Push-Location $work
        $env:DIVOT_DATA_DIR = "$Root\ctc\CE"
        try {
            foreach ($k in 0, 1) { AbsAll $k "runs" "results" $grid -Ensemble }
            if ($StepList -contains "sig") {
                foreach ($metric in "score", "div") {
                    Run @((S "significance.py"), "--method", "hybrid_2b_1ck_ens_abs", "--baselines", "hybrid_2b_1ck_abs",
                          "b0_classical", "hybrid_2b_1ck_ens_rel", "--metric", $metric,
                          "--out", "results\SIGNIFICANCE_hybrid_2b_1ck_ens_abs_$metric.md")
                }
                Run @((S "collect_seeds.py"))
            }
        } finally {
            Pop-Location
        }
    }
}
Write-Host "done" -ForegroundColor Green
