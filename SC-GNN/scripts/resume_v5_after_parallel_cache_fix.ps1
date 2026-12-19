$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent $PSScriptRoot
$python = Join-Path $repo ".venv\Scripts\python.exe"
$results = Join-Path $repo "results_v5"
$status = Join-Path $results "pipeline_status.log"
Set-Location -LiteralPath $repo
function Status([string]$message) { "$(Get-Date -Format o) $message" | Add-Content $status }
function Run-Python([string]$name, [string[]]$arguments) {
    Status "START $name"
    # Windows PowerShell 5 wraps any native stderr output as a
    # NativeCommandError.  With the script-wide Stop preference, harmless
    # PyTorch warnings therefore terminated the queue even when Python was
    # still successful.  Let the native process finish and decide failure
    # exclusively from its exit code.
    $savedErrorActionPreference = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    & $python @arguments 1>> "$results/$name.log" 2>> "$results/$name.err"
    $pythonExitCode = $LASTEXITCODE
    $ErrorActionPreference = $savedErrorActionPreference
    if ($pythonExitCode -ne 0) { Status "FAILED $name exit=$pythonExitCode"; throw "$name failed" }
    Status "DONE $name"
}

Run-Python "tests_after_parallel_cache_fix" @("scripts/run_correctness_tests.py")
Run-Python "opf_case118_resume" @("scripts/run_opf_scaling_v5.py", "--case", "118", "--output", "results_v5/opf_case118.json", "--device", "cuda", "--resume")
Run-Python "opf_case57_resume" @("scripts/run_opf_scaling_v5.py", "--case", "57", "--output", "results_v5/opf_case57.json", "--device", "cuda", "--resume")
Run-Python "opf_case500" @("scripts/run_opf_scaling_v5.py", "--case", "500", "--output", "results_v5/opf_case500.json", "--device", "cuda", "--resume")
Run-Python "opf_topology_shift" @("scripts/run_opf_generalization_v5.py", "--mode", "topology", "--output", "results_v5/opf_topology_shift.json", "--device", "cuda", "--resume")
Run-Python "opf_sample_efficiency" @("scripts/run_opf_generalization_v5.py", "--mode", "sample", "--output", "results_v5/opf_sample_efficiency.json", "--device", "cuda", "--resume")
Status "V5 core experiments complete; statistics and report remain"
