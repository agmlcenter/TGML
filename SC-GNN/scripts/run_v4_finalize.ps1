param(
    [Parameter(Mandatory = $true)]
    [int]$PipelineProcessId
)

$ErrorActionPreference = "Stop"
$Workspace = Split-Path -Parent $PSScriptRoot
$Results = Join-Path $Workspace "results_v4"
$StatusLog = Join-Path $Results "pipeline_status.log"
$Python = Join-Path $Workspace ".venv\Scripts\python.exe"
Set-Location -LiteralPath $Workspace

while (Get-Process -Id $PipelineProcessId -ErrorAction SilentlyContinue) {
    Start-Sleep -Seconds 30
}

$status = Get-Content -LiteralPath $StatusLog -Raw
if ($status -notmatch "Core V4 experiment pipeline complete") {
    Add-Content -LiteralPath $StatusLog -Value ("{0} Finalization withheld because the core pipeline did not complete" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"))
    exit 1
}

& $Python "scripts/summarize_v4.py" 1>> (Join-Path $Results "summarize_v4.log") 2>> (Join-Path $Results "summarize_v4.err")
if ($LASTEXITCODE -ne 0) {
    Add-Content -LiteralPath $StatusLog -Value ("{0} V4 summarizer failed exit={1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $LASTEXITCODE)
    exit $LASTEXITCODE
}
Add-Content -LiteralPath $StatusLog -Value ("{0} V4 statistics and summary complete" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"))
