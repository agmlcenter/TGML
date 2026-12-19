param(
    [int]$TrainGraphs = 1000,
    [int]$EvalGraphs = 250,
    [int]$Epochs = 50,
    [switch]$Resume
)

$ErrorActionPreference = "Stop"
$Python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $Python)) { throw "Run .\setup.ps1 first." }
$Arguments = @(
    (Join-Path $PSScriptRoot "scripts\run_pascal_voc_sp.py"),
    "--data-root", (Join-Path $PSScriptRoot "data\LRGB"),
    "--output-root", (Join-Path $PSScriptRoot "results_v2\pascal_voc_sp_ablation"),
    "--models", "st_a,st_c", "--seeds", "42", "--epochs", $Epochs,
    "--batch-size", 4, "--hidden", 96, "--layers", 6,
    "--projections", 64, "--cg-iterations", 24,
    "--max-train-graphs", $TrainGraphs, "--max-eval-graphs", $EvalGraphs
)
if ($Resume) { $Arguments += "--resume" }
& $Python @Arguments
if ($LASTEXITCODE -ne 0) { throw "Pascal expensive ablation failed." }
