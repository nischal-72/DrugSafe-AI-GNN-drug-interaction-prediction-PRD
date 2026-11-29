<#
.SYNOPSIS
Sequential, resumable GPU launcher for Milestone A3b experiments (6 GB VRAM safe).

.DESCRIPTION
Runs A3b experiments in the prescribed order using batch_size=128 and accum_steps=4
(effective batch size = 512) to fit comfortably on a 6 GB GPU (e.g., RTX 4050 Laptop).
Existing result JSONs under results/runs/ are skipped automatically on re-run.
#>
param(
    [switch]$IncludeS2ModelSeeds,
    [switch]$IncludeS2Ablations,
    [int]$BatchSize = 128,
    [int]$AccumSteps = 4,
    [string]$Python = ".venv\Scripts\python.exe"
)

$ErrorActionPreference = "Stop"

function Invoke-Step {
    param([string]$Label, [string[]]$ArgsList)
    Write-Host "`n============================================================" -ForegroundColor Cyan
    Write-Host "[A3b] $Label" -ForegroundColor Cyan
    Write-Host "Command: $Python $($ArgsList -join ' ')" -ForegroundColor DarkGray
    Write-Host "============================================================" -ForegroundColor Cyan
    & $Python @ArgsList
    if ($LASTEXITCODE -ne 0) {
        throw "Step failed ($LASTEXITCODE): $Label"
    }
}

# 1. Noise study for gnn_siamese: s3 & s2, split seeds 0..4, model seeds 1..2
Invoke-Step "1/7 gnn_siamese noise study (s3 & s2, ms 1..2)" @(
    "scripts/run_matrix.py", "--models", "gnn_siamese",
    "--strategies", "cold_drug_s3", "cold_drug_s2",
    "--model-seeds", "1", "2",
    "--device", "cuda", "--batch-size", "$BatchSize", "--accum-steps", "$AccumSteps", "--save-probs"
)

# 2. gnn_coattn: tune on cold_drug_s3 seed 0, then s3 split seeds 0..4 x model seeds 0..2
Invoke-Step "2a/7 gnn_coattn tune on cold_drug_s3 seed 0 (ms 0)" @(
    "scripts/run_baseline.py", "--model", "gnn_coattn", "--strategy", "cold_drug_s3",
    "--seed", "0", "--model-seeds", "0", "--tune",
    "--device", "cuda", "--batch-size", "$BatchSize", "--accum-steps", "$AccumSteps", "--save-probs"
)
Invoke-Step "2b/7 gnn_coattn cold_drug_s3 split seeds 0..4 x model seeds 0..2" @(
    "scripts/run_matrix.py", "--models", "gnn_coattn", "--strategies", "cold_drug_s3",
    "--model-seeds", "0", "1", "2",
    "--device", "cuda", "--batch-size", "$BatchSize", "--accum-steps", "$AccumSteps", "--save-probs"
)

# 3. gnn_coattn: tune on cold_drug_s2 seed 0, then s2 split seeds 0..4 x model seed 0
Invoke-Step "3a/7 gnn_coattn tune on cold_drug_s2 seed 0 (ms 0)" @(
    "scripts/run_baseline.py", "--model", "gnn_coattn", "--strategy", "cold_drug_s2",
    "--seed", "0", "--model-seeds", "0", "--tune",
    "--device", "cuda", "--batch-size", "$BatchSize", "--accum-steps", "$AccumSteps", "--save-probs"
)
Invoke-Step "3b/7 gnn_coattn cold_drug_s2 split seeds 0..4 x model seed 0" @(
    "scripts/run_matrix.py", "--models", "gnn_coattn", "--strategies", "cold_drug_s2",
    "--model-seeds", "0",
    "--device", "cuda", "--batch-size", "$BatchSize", "--accum-steps", "$AccumSteps", "--save-probs"
)

# 4. Optional: gnn_coattn cold_drug_s2 model seeds 1..2
if ($IncludeS2ModelSeeds) {
    Invoke-Step "4/7 gnn_coattn cold_drug_s2 model seeds 1..2" @(
        "scripts/run_matrix.py", "--models", "gnn_coattn", "--strategies", "cold_drug_s2",
        "--model-seeds", "1", "2",
        "--device", "cuda", "--batch-size", "$BatchSize", "--accum-steps", "$AccumSteps", "--save-probs"
    )
}

# 5. gnn_coattn random seed 0 and cold_pair_s1 seed 0, each with its own tuning
Invoke-Step "5a/7 gnn_coattn random seed 0 (tune)" @(
    "scripts/run_baseline.py", "--model", "gnn_coattn", "--strategy", "random",
    "--seed", "0", "--model-seeds", "0", "--tune",
    "--device", "cuda", "--batch-size", "$BatchSize", "--accum-steps", "$AccumSteps", "--save-probs"
)
Invoke-Step "5b/7 gnn_coattn cold_pair_s1 seed 0 (tune)" @(
    "scripts/run_baseline.py", "--model", "gnn_coattn", "--strategy", "cold_pair_s1",
    "--seed", "0", "--model-seeds", "0", "--tune",
    "--device", "cuda", "--batch-size", "$BatchSize", "--accum-steps", "$AccumSteps", "--save-probs"
)

# 6. Ablations on cold_drug_s3, split seeds 0..4, model seed 0 (using tuned gnn_coattn s3 config)
$Ablations = @(
    @{ Name = "gnn_coattn_gat";          Flags = @("--encoder", "gat") },
    @{ Name = "gnn_coattn_no_edge";      Flags = @("--no-edge-features") },
    @{ Name = "gnn_coattn_siamese_head"; Flags = @("--pair-mode", "siamese") },
    @{ Name = "gnn_coattn_fp";           Flags = @("--use-fingerprint") },
    @{ Name = "gnn_coattn_single_drug1"; Flags = @("--pair-mode", "single_drug1") }
)

foreach ($ab in $Ablations) {
    Invoke-Step "6/7 Ablation $($ab.Name) on cold_drug_s3" (@(
        "scripts/run_matrix.py", "--models", "gnn_coattn", "--strategies", "cold_drug_s3",
        "--model-seeds", "0", "--tuning-model", "gnn_coattn", "--output-model-name", $ab.Name,
        "--device", "cuda", "--batch-size", "$BatchSize", "--accum-steps", "$AccumSteps"
    ) + $ab.Flags)
}

# 7. Optional: same ablations on cold_drug_s2
if ($IncludeS2Ablations) {
    foreach ($ab in $Ablations) {
        Invoke-Step "7/7 Ablation $($ab.Name) on cold_drug_s2" (@(
            "scripts/run_matrix.py", "--models", "gnn_coattn", "--strategies", "cold_drug_s2",
            "--model-seeds", "0", "--tuning-model", "gnn_coattn", "--output-model-name", $ab.Name,
            "--device", "cuda", "--batch-size", "$BatchSize", "--accum-steps", "$AccumSteps"
        ) + $ab.Flags)
    }
}

# Regenerate summary reports
Invoke-Step "Reports: aggregate, compare, noise study, ablations" @(
    "-c",
    "import subprocess, sys; [subprocess.check_call([sys.executable, s]) for s in ('scripts/aggregate_results.py', 'scripts/compare_models.py', 'scripts/noise_study.py', 'scripts/ablation_table.py')]"
)

