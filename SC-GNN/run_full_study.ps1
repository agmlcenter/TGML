param(
    [int]$Runs = 10,
    [int]$Epochs = 300,
    [int]$SyntheticEpochs = 200,
    [int]$BatchSize = 32,
    [string]$Models = "gcn,gin,gat,degree_gate,local_gate,fixed_er,fixed_feature,random_er,stopgrad,st_a,st_b"
)

$ErrorActionPreference = "Stop"
$Runner = Join-Path $PSScriptRoot "run_experiments.ps1"
& (Join-Path $PSScriptRoot "run_tests.ps1")
& $Runner -Task diagnostics -Dataset "PROTEINS,ENZYMES,IMDB-BINARY,MUTAG"
& $Runner -Task synthetic -Models $Models -Runs $Runs -Epochs $SyntheticEpochs
foreach ($Dataset in @("PROTEINS", "ENZYMES", "IMDB-BINARY", "MUTAG")) {
    & $Runner -Task real -Dataset $Dataset -Models $Models -Runs $Runs -Epochs $Epochs -BatchSize $BatchSize
}
Write-Host "Full study completed. Results are under .\results."

