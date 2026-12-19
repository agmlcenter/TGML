param(
    [ValidateSet("diagnostics", "synthetic", "real")]
    [string]$Task = "synthetic",
    [string]$Dataset = "PROTEINS",
    [string]$Models = "gcn,gin,gat,diffwire,fosr,sdrf,degree_gate,local_gate,fixed_er,fixed_feature,random_er,stopgrad,st_a,st_b,st_c,st_d",
    [int]$Runs = 5,
    [int]$Epochs = 200,
    [int]$BatchSize = 32
)

$ErrorActionPreference = "Stop"
$Python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $Python)) { throw "Run .\setup.ps1 first." }

$Common = @("--data-root", (Join-Path $PSScriptRoot "data"), "--output-root", (Join-Path $PSScriptRoot "results"))
if ($Task -eq "diagnostics") {
    & $Python (Join-Path $PSScriptRoot "scripts\dataset_diagnostics.py") @Common --datasets ($Dataset -split ',')
} elseif ($Task -eq "synthetic") {
    & $Python (Join-Path $PSScriptRoot "scripts\run_synthetic.py") @Common --models $Models --runs $Runs --epochs $Epochs
} else {
    & $Python (Join-Path $PSScriptRoot "scripts\run_graph_classification.py") @Common --dataset $Dataset --models $Models --runs $Runs --epochs $Epochs --batch-size $BatchSize
}

