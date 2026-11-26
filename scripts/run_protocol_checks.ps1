# Author: Hoang Nhut Huynh
# Protocol checks requested by the J-BHI v4 review (peer_review_jbhi_v4.md, roadmap items 1, 2, 4).
# Every step is skipped if its output exists, so the script can be re-run after Ctrl+C / a reboot
# (an interrupted detector training is resumed with --resume).
#
#   overlap : crop overlap from the GT annotations (CPU, minutes) + cluster bootstrap        [M3]
#   b1      : B1 host baseline on folds 0,1,2 x -B1Seeds replicates (results\b1_host[_s<k>])  [M1, DA-1]
#   fold2   : proposed system on the random split, 3 seeds + 1ck ensemble                    [DA-1, M6]
#   sm      : size-matched control, split 3 in splits_sm\ (6bba subset with as many annotated
#             nodes as the 44b6 training set -> 44b6 eval), B0 + B1 + proposed -> results_sm\  [M2, DA-2]
#   summary : results\PROTOCOL_CHECKS.md + significance tables
#
#   powershell -ExecutionPolicy Bypass -File scripts\run_protocol_checks.ps1
#   powershell -ExecutionPolicy Bypass -File scripts\run_protocol_checks.ps1 -Steps overlap
#   powershell -ExecutionPolicy Bypass -File scripts\run_protocol_checks.ps1 -Steps "b1,summary" -B1Seeds "1,2"
#   powershell -ExecutionPolicy Bypass -File scripts\run_protocol_checks.ps1 -Steps "sm,summary" -B1Epochs 9
#     (size-matched B1 with as many optimizer steps as fold 0: 19 movies give ~1/3 of its windows -> results_sm\b1_host_ep9[_s<k>])
# GPU budget on the RTX 5060 (8 GB): b1 ~ 7 runs, fold2 2 detector trainings, sm 3 trainings + 1-3 B1 runs.
[CmdletBinding(PositionalBinding = $false)]
param([string]$Steps = "overlap,b1,fold2,sm,summary",
      [string]$Repo = "..\third_party\kaggle-cell-tracking-competition",
      [string]$B1Seeds = "0,1,2", [string]$Seeds = "0,1,2", [string]$B1Folds = "0,1,2",
      [int]$B1Epochs = 3)
$ErrorActionPreference = "Stop"
function ParseList([string]$s) { @($s -split '[,\s]+' | Where-Object { $_ -ne "" }) }
$StepList = ParseList $Steps
$B1SeedList = @(ParseList $B1Seeds | ForEach-Object { [int]$_ })
$SeedList = @(ParseList $Seeds | ForEach-Object { [int]$_ })
$B1FoldList = @(ParseList $B1Folds | ForEach-Object { [int]$_ })
Write-Host "steps: $($StepList -join ', ') | B1 seeds: $($B1SeedList -join ', ') | seeds: $($SeedList -join ', ')" -ForegroundColor Yellow

function Run([string[]]$cmd) {
    Write-Host ">> python $($cmd -join ' ')" -ForegroundColor Cyan
    & python @cmd
    if ($LASTEXITCODE -ne 0) { throw "failed: python $($cmd -join ' ')" }
}
function Sfx([int]$s) { if ($s -eq 0) { "" } else { "_s$s" } }

# ---- B1 (host baseline): one run per (fold, replicate); the host CLI has no seed -> replicates differ by chance
function B1([int]$k, [int]$rep, [string]$splitsDir, [string]$outRoot, [string]$tag) {
    $sfx = Sfx $rep
    $ep = if ($B1Epochs -eq 3) { "" } else { "_ep$B1Epochs" }   # 3 = host default; other values get their own dirs
    $out = "$outRoot\b1_host$ep$sfx"
    if (Test-Path "$out\fold_$k\per_movie.csv") { Write-Host "skip $out\fold_$k" -ForegroundColor DarkGray; return }
    Run @("scripts\run_b1_host.py", "--repo", $Repo, "--fold", "$k", "--splits-dir", $splitsDir,
          "--method", "divot_b1_host$tag$ep$sfx", "--out", $out, "--epochs", "$B1Epochs")
}

# ---- proposed system: two-branch training -> single-checkpoint (1ck) runs -> 3-seed 1ck ensemble
function Proposed([int]$k, [string]$foldsFile, [string]$runRoot, [string]$resRoot) {
    $ff = @("--folds-file", $foldsFile)
    foreach ($s in $SeedList) {
        $sfx = Sfx $s
        $run = "$runRoot\g2_2b$sfx\fold_$k"
        $log = "$run\train_log.csv"
        if (-not ((Test-Path $log) -and ((Import-Csv $log | Measure-Object).Count -ge 40) -and (Test-Path "$run\best.pt"))) {
            $a = @("scripts\train_detector.py", "--fold", "$k", "--seed", "$s", "--context", "1", "--arch", "twobranch",
                   "--out", "$runRoot\g2_2b$sfx") + $ff
            if (Test-Path "$run\last.pt") { $a += "--resume" }
            Run $a
        }
        $one = "$runRoot\g2_2b_1ck$sfx\fold_$k"
        if (-not (Test-Path "$one\best.pt")) {
            New-Item -ItemType Directory -Force -Path $one | Out-Null
            Copy-Item "$run\best.pt", "$run\config.json" $one
        }
        if (-not (Test-Path "$one\det_report_count.json")) {
            Run (@("scripts\eval_detector.py", "--fold", "$k", "--count-mode", "permovie", "--run", $one) + $ff)
        }
        $res = "$resRoot\hybrid_2b_1ck_rel$sfx"
        if (-not (Test-Path "$res\fold_$k\summary.json")) {
            Run (@("scripts\eval_hybrid.py", "--fold", "$k", "--nodes", "g2", "--run", $one, "--node-run", $one,
                   "--refine", "--merge-mode", "relative", "--out", $res) + $ff)
        }
    }
    if ($SeedList.Count -lt 3) { return }
    $ens = "$runRoot\g2_2b_1ck_ens\fold_$k"
    if (-not (Test-Path "$ens\det_report_count.json")) {
        $members = @($SeedList | ForEach-Object { "$runRoot\g2_2b_1ck$(Sfx $_)\fold_$k" })
        Run (@("scripts\eval_detector.py", "--fold", "$k", "--count-mode", "permovie", "--run", $ens,
               "--div-ckpt", "none", "--ensemble") + $members + $ff)
    }
    $res = "$resRoot\hybrid_2b_1ck_ens_rel"
    if (-not (Test-Path "$res\fold_$k\summary.json")) {
        Run (@("scripts\eval_hybrid.py", "--fold", "$k", "--nodes", "g2", "--run", $ens, "--node-run", $ens,
               "--refine", "--merge-mode", "relative", "--out", $res) + $ff)
    }
}

if ($StepList -contains "overlap") {
    if (-not (Test-Path "splits\crop_overlap.json")) { Run @("scripts\crop_overlap.py") }
    foreach ($m in "score", "edge", "div") {
        Run @("scripts\significance_cluster.py", "--method", "hybrid_2b_1ck_ens_rel", "--metric", $m)
    }
}

if ($StepList -contains "b1") {
    foreach ($k in $B1FoldList) { foreach ($r in $B1SeedList) { B1 $k $r "splits" "results" "" } }
}

if ($StepList -contains "fold2") {
    Proposed 2 "splits\folds_full.json" "runs" "results"
}

if ($StepList -contains "sm") {
    if (-not (Test-Path "splits_sm\folds_full.json")) { Run @("scripts\make_size_matched_split.py") }
    if (-not (Test-Path "results_sm\b0_classical\fold_3\per_movie.csv")) {
        Run @("scripts\run_b0_classical.py", "--folds-file", "splits_sm\folds_full.json", "--fold", "3",
              "--out", "results_sm\b0_classical")
    }
    foreach ($r in $B1SeedList) { B1 3 $r "splits_sm" "results_sm" "_sm" }
    Proposed 3 "splits_sm\folds_full.json" "runs_sm" "results_sm"
}

if ($StepList -contains "summary") {
    Run @("scripts\protocol_summary.py")
    Run @("scripts\significance.py", "--method", "hybrid_2b_1ck_ens_rel", "--baselines", "b1_host", "b0_classical",
          "hybrid_2b_1ck_rel", "--folds", "0", "1", "--out", "results\SIGNIFICANCE_hybrid_2b_1ck_ens_rel_b1reps.md")
    if (Test-Path "results\hybrid_2b_1ck_ens_rel\fold_2\per_movie.csv") {
        Run @("scripts\significance.py", "--method", "hybrid_2b_1ck_ens_rel", "--baselines", "b1_host", "b0_classical",
              "--folds", "2", "--out", "results\SIGNIFICANCE_hybrid_2b_1ck_ens_rel_fold2.md")
    }
    if (Test-Path "results_sm\hybrid_2b_1ck_ens_rel\fold_3\per_movie.csv") {
        Run @("scripts\significance.py", "--results", "results_sm", "--method", "hybrid_2b_1ck_ens_rel",
              "--baselines", "b1_host", "b0_classical", "--folds", "3", "--out", "results_sm\SIGNIFICANCE_hybrid_2b_1ck_ens_rel_sm.md")
    }
}
Write-Host "done -> results\PROTOCOL_CHECKS.md, results\SIGNIFICANCE_CLUSTER_*.md" -ForegroundColor Green
