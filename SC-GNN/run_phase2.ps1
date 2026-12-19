param(
    [int]$Runs = 10,
    [int]$Epochs = 250,
    [int]$TuningTrials = 12,
    [int]$TuningRuns = 3,
    [switch]$SkipTuning,
    [switch]$Resume
)

$ErrorActionPreference = "Stop"
$Python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $Python)) { throw "Run .\setup.ps1 first." }
$Models = "gcn,gin,gat,diffwire,fosr,sdrf,degree_gate,local_gate,fixed_er,fixed_feature,random_er,stopgrad,st_a,st_b,st_c,st_d"
$DataRoot = Join-Path $PSScriptRoot "data"
$OutputRoot = Join-Path $PSScriptRoot "results_v2"

& (Join-Path $PSScriptRoot "run_tests.ps1")
$C3Output = Join-Path $OutputRoot "c3_expressivity.json"
if ($Resume -and (Test-Path -LiteralPath $C3Output)) {
    Write-Host "Resume: keeping completed C3 experiment."
} else {
    & $Python (Join-Path $PSScriptRoot "scripts\run_c3_expressivity.py") --models "gcn,gin,gat,fixed_er,st_a,st_c,st_d" --runs $Runs --epochs 150 --output-root $OutputRoot
    if ($LASTEXITCODE -ne 0) { throw "C3 experiment failed." }
}

$SyntheticOutput = Join-Path $OutputRoot "synthetic_bottleneck.json"
if ($Resume -and (Test-Path -LiteralPath $SyntheticOutput)) {
    Write-Host "Resume: keeping completed hard synthetic experiment."
} else {
    & $Python (Join-Path $PSScriptRoot "scripts\run_synthetic.py") --models $Models --runs $Runs --epochs $Epochs --graphs 600 --cross-edges 1 2 4 --layers 6 --data-root $DataRoot --output-root $OutputRoot
    if ($LASTEXITCODE -ne 0) { throw "Hard synthetic experiment failed." }
}

foreach ($Dataset in @("PROTEINS", "ENZYMES", "IMDB-BINARY")) {
    $TuningFile = Join-Path $OutputRoot "tuning\$($Dataset.ToLower())_tuning.json"
    if (-not $SkipTuning) {
        $TuningArgs = @("--dataset", $Dataset, "--models", $Models, "--trials", $TuningTrials, "--tuning-runs", $TuningRuns, "--epochs", 120, "--data-root", $DataRoot, "--output-root", (Join-Path $OutputRoot "tuning"))
        if ($Resume) { $TuningArgs += "--resume" }
        & $Python (Join-Path $PSScriptRoot "scripts\tune_hyperparameters.py") @TuningArgs
        if ($LASTEXITCODE -ne 0) { throw "Tuning failed for $Dataset." }
    }
    $EvaluationArgs = @("--dataset", $Dataset, "--models", $Models, "--runs", $Runs, "--epochs", $Epochs, "--data-root", $DataRoot, "--output-root", $OutputRoot, "--tuning-file", $TuningFile)
    if ($Resume) { $EvaluationArgs += "--resume" }
    & $Python (Join-Path $PSScriptRoot "scripts\run_graph_classification.py") @EvaluationArgs
    if ($LASTEXITCODE -ne 0) { throw "Final evaluation failed for $Dataset." }
}
Write-Host "Phase 2 completed. Results are under .\results_v2."

