# Author: Hoang Nhut Huynh
# Cross-dataset check on Cell Tracking Challenge data: the SAME pipeline as Biohub
# (B0, proposed two-branch 1ck x seeds, 3-seed ensemble, paired significance), specimen-disjoint folds
# (CTC sequence 01 -> 02 and 02 -> 01). Runs in its own work dir, so Biohub results/runs/cache are untouched:
#   data : <root>\ctc\<Dataset>\train\*.zarr|*.geff        (import_ctc.py, once)
#   work : <root>\ctc_work\<Dataset>\{splits,cache,runs,results}
# Every step is skipped if its output exists; an interrupted training resumes.
#
#   powershell -ExecutionPolicy Bypass -File scripts\run_ctc.ps1 -Dataset DRO
#   powershell -ExecutionPolicy Bypass -File scripts\run_ctc.ps1 -Dataset CE -Seeds 0 -BatchSize 2
#   CE4 = CE at 4x in-plane downsampling (resolution check): same imported data and folds as CE,
#   own work dir ctc_work\CE4, so the CE results stay untouched:
#   powershell -ExecutionPolicy Bypass -File scripts\run_ctc.ps1 -Dataset CE4 -Seeds 0 -Folds 1 -BatchSize 1
[CmdletBinding(PositionalBinding = $false)]
param([ValidateSet("DRO", "CE", "CE4")][string]$Dataset = "DRO", [string]$Seeds = "0,1,2", [string]$Folds = "0,1",
      [int]$BatchSize = 4, [int]$Patience = 0)
$ErrorActionPreference = "Stop"
function ParseList([string]$s) { @($s -split '[,\s]+' | Where-Object { $_ -ne "" } | ForEach-Object { [int]$_ }) }
$SeedList = ParseList $Seeds
$FoldList = ParseList $Folds

$Repo = (Resolve-Path "$PSScriptRoot\..").Path
$Root = Split-Path $Repo
# per-dataset import settings (see import_ctc.py): tile side / z crop are multiples of ds_xy*8 and 8
$Cfg = @{
    # Sel: node operating point. DRO GT is sparse (no cell count to train the count model), so one absolute
    # score threshold is tuned on VAL, exactly as B0 tunes its DoG threshold. CE GT is dense: count model.
    DRO = @{ Zip = "Fluo-N3DL-DRO.zip"; Ds = "1,4,4"; Tag = "abs"; B0 = @();
             Sel = @("--count-source", "abs", "--ratios", "0.05", "0.1", "0.15", "0.2", "0.3", "0.4", "0.5");
             Import = @("--prefix", "dro", "--tile", "256", "--multiple", "32", "--z-range", "8:120") }
    # B0 on CE: the frame is zero-padded to a square, so the DoG must not fire on the pad step (--ignore-pad)
    CE  = @{ Zip = "Fluo-N3DH-CE.zip"; Ds = "1,8,8"; Tag = "rel"; Sel = @();
             B0 = @("--ignore-pad", "--cache-dir", "cache\b0_candidates_nopad");
             Import = @("--prefix", "ce", "--pad", "--multiple", "64", "--z-range", "2:34", "--chunk", "20",
                        "--dense", "--target-nn", "9") }
}
$Cfg.CE4 = $Cfg.CE.Clone()
$Cfg.CE4.Ds = "1,4,4"; $Cfg.CE4.Data = "CE"; $Cfg.CE4.Splits = "CE"
$Cfg = $Cfg[$Dataset]
$Data = "$Root\ctc\$(if ($Cfg.Data) { $Cfg.Data } else { $Dataset })"
$Work = "$Root\ctc_work\$Dataset"
Write-Host "dataset $Dataset | seeds $($SeedList -join ',') | folds $($FoldList -join ',') | work $Work" -ForegroundColor Yellow

function Run([string[]]$cmd) {
    Write-Host ">> python $($cmd -join ' ')" -ForegroundColor Cyan
    & python @cmd
    if ($LASTEXITCODE -ne 0) { throw "failed: python $($cmd -join ' ')" }
}
function S([string]$name) { "$Repo\scripts\$name" }

if (-not (Test-Path "$Data\IMPORT_OK")) {
    Run (@((S "import_ctc.py"), "--zip", "$Root\$($Cfg.Zip)", "--out", $Data) + $Cfg.Import)
}
New-Item -ItemType Directory -Force -Path $Work | Out-Null
Push-Location $Work
$env:DIVOT_DATA_DIR = $Data
try {
    if (-not (Test-Path "splits\folds_full.json")) {
        if ($Cfg.Splits) {                                     # identical folds to the reference run
            New-Item -ItemType Directory -Force -Path "splits" | Out-Null
            Copy-Item "$Root\ctc_work\$($Cfg.Splits)\splits\*.json" "splits"
        } else { Run @((S "make_splits.py"), "--out-dir", "splits") }
    }
    Run @((S "prepare_cache.py"), "--ds", $Cfg.Ds)

    $todo = @($FoldList | Where-Object { -not (Test-Path "results\b0_classical\fold_$_\summary.json") })
    if ($todo.Count) { Run (@((S "run_b0_classical.py"), "--fold") + ($todo | ForEach-Object { "$_" }) + $Cfg.B0) }

    foreach ($k in $FoldList) {
        foreach ($s in $SeedList) {
            $sfx = if ($s -eq 0) { "" } else { "_s$s" }
            $run = "runs\g2_2b$sfx\fold_$k"
            $full = (Test-Path "$run\train_log.csv") -and
                    ((Import-Csv "$run\train_log.csv" | Measure-Object).Count -ge 40)
            $done = (Test-Path "$run\best.pt") -and ((Test-Path "$run\early_stop.txt") -or $full)
            if (-not $done) {
                $a = @((S "train_detector.py"), "--fold", "$k", "--seed", "$s", "--arch", "twobranch",
                       "--out", "runs\g2_2b$sfx", "--batch-size", "$BatchSize", "--patience", "$Patience")
                if (Test-Path "$run\last.pt") { $a += "--resume" }
                Run $a
            }
            $one = "runs\g2_2b_1ck$sfx\fold_$k"                 # one checkpoint: nodes AND divisions
            if (-not (Test-Path "$one\best.pt")) {
                New-Item -ItemType Directory -Force -Path $one | Out-Null
                Copy-Item "$run\best.pt", "$run\config.json" $one
            }
            if (-not (Test-Path "$one\det_report_count.json")) {
                Run @((S "eval_detector.py"), "--fold", "$k", "--count-mode", "permovie", "--run", $one)
            }
            if (-not (Test-Path "results\hybrid_2b_1ck_$($Cfg.Tag)$sfx\fold_$k\summary.json")) {
                Run (@((S "eval_hybrid.py"), "--fold", "$k", "--nodes", "g2", "--run", $one, "--node-run", $one,
                       "--refine", "--merge-mode", "relative", "--out", "results\hybrid_2b_1ck_$($Cfg.Tag)$sfx") + $Cfg.Sel)
            }
        }
        if ($SeedList.Count -ge 3) {                              # 3-seed ensemble of the 1ck runs
            $ens = "runs\g2_2b_1ck_ens\fold_$k"
            if (-not (Test-Path "$ens\det_report_count.json")) {
                Run @((S "eval_detector.py"), "--fold", "$k", "--count-mode", "permovie", "--run", $ens,
                      "--div-ckpt", "none", "--ensemble", "runs\g2_2b_1ck\fold_$k", "runs\g2_2b_1ck_s1\fold_$k",
                      "runs\g2_2b_1ck_s2\fold_$k")
            }
            if (-not (Test-Path "results\hybrid_2b_1ck_ens_$($Cfg.Tag)\fold_$k\summary.json")) {
                Run (@((S "eval_hybrid.py"), "--fold", "$k", "--nodes", "g2", "--run", $ens, "--node-run", $ens,
                       "--refine", "--merge-mode", "relative", "--out", "results\hybrid_2b_1ck_ens_$($Cfg.Tag)") + $Cfg.Sel)
            }
        }
    }
    Run @((S "collect_results.py"))
    Run @((S "collect_seeds.py"))
    $one = "hybrid_2b_1ck_$($Cfg.Tag)"
    $m = if ($SeedList.Count -ge 3) { "hybrid_2b_1ck_ens_$($Cfg.Tag)" } else { $one }
    $b = if ($m -ne $one) { @($one, "b0_classical") } else { @("b0_classical") }
    Run (@((S "significance.py"), "--method", $m, "--baselines") + $b)
} finally {
    Pop-Location
}
Write-Host "done: $Work\results" -ForegroundColor Green
