param(
    [int]$DownloadProcessId,
    [int]$CycleProcessId
)
$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent $PSScriptRoot
$python = Join-Path $repo ".venv\Scripts\python.exe"
$results = Join-Path $repo "results_v5"
$status = Join-Path $results "pipeline_status.log"
Set-Location -LiteralPath $repo

function Status([string]$message) { "$(Get-Date -Format o) $message" | Add-Content $status }
function Wait-Checked($process, [string]$name) {
    $process.WaitForExit()
    if ($process.ExitCode -ne 0) { Status "FAILED $name exit=$($process.ExitCode)"; throw "$name failed" }
    Status "DONE $name"
}

Status "waiting for dataset PID $DownloadProcessId and cycle PID $CycleProcessId"
foreach ($processId in @($DownloadProcessId, $CycleProcessId)) {
    while (Get-Process -Id $processId -ErrorAction SilentlyContinue) { Start-Sleep -Seconds 30 }
}
$downloadMessages = Get-Content "$results/download_opf.err" -Raw
if ($downloadMessages -match "Traceback|HTTPError|RuntimeError|FileNotFoundError") {
    throw "OPF download/process log contains a real error"
}
Status "datasets and cycle experiments complete"

& $python "scripts/run_correctness_tests.py" 1>> "$results/tests.log" 2>> "$results/tests.err"
if ($LASTEXITCODE -ne 0) { throw "correctness tests failed" }
Status "correctness tests passed"

$small = @()
foreach ($case in @(30, 57, 118)) {
    $small += Start-Process -FilePath $python -ArgumentList @(
        "scripts/run_opf_scaling_v5.py", "--case", "$case", "--output", "results_v5/opf_case$case.json",
        "--device", "cuda", "--resume"
    ) -WorkingDirectory $repo -RedirectStandardOutput "$results/opf_case$case.log" `
      -RedirectStandardError "$results/opf_case$case.err" -WindowStyle Hidden -PassThru
}
Status "started concurrent scaling cases 30,57,118"
for ($index = 0; $index -lt $small.Count; $index++) { Wait-Checked $small[$index] "scaling case$(@(30,57,118)[$index])" }

$large = Start-Process -FilePath $python -ArgumentList @(
    "scripts/run_opf_scaling_v5.py", "--case", "500", "--output", "results_v5/opf_case500.json",
    "--device", "cuda", "--resume"
) -WorkingDirectory $repo -RedirectStandardOutput "$results/opf_case500.log" `
  -RedirectStandardError "$results/opf_case500.err" -WindowStyle Hidden -PassThru
Status "started scaling case500"
Wait-Checked $large "scaling case500"

$topology = Start-Process -FilePath $python -ArgumentList @(
    "scripts/run_opf_generalization_v5.py", "--mode", "topology", "--output", "results_v5/opf_topology_shift.json",
    "--device", "cuda", "--resume"
) -WorkingDirectory $repo -RedirectStandardOutput "$results/opf_topology_shift.log" `
  -RedirectStandardError "$results/opf_topology_shift.err" -WindowStyle Hidden -PassThru
$sample = Start-Process -FilePath $python -ArgumentList @(
    "scripts/run_opf_generalization_v5.py", "--mode", "sample", "--output", "results_v5/opf_sample_efficiency.json",
    "--device", "cuda", "--resume"
) -WorkingDirectory $repo -RedirectStandardOutput "$results/opf_sample_efficiency.log" `
  -RedirectStandardError "$results/opf_sample_efficiency.err" -WindowStyle Hidden -PassThru
Status "started concurrent case118 topology-shift and sample-efficiency runs"
Wait-Checked $topology "topology shift"
Wait-Checked $sample "sample efficiency"
Status "V5 core experiments complete; statistics and report remain"
