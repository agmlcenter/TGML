param(
    [string]$Python = "python",
    [string]$TorchVersion = "2.13.0",
    [string]$TorchVisionVersion = "0.28.0",
    [string]$CudaIndex = "cu130"
)

$ErrorActionPreference = "Stop"
$RepoRoot = $PSScriptRoot
$VenvPython = Join-Path $RepoRoot ".venv\Scripts\python.exe"

if (-not (Test-Path -LiteralPath $VenvPython)) {
    & $Python -m venv --system-site-packages (Join-Path $RepoRoot ".venv")
}

& $VenvPython -m pip install --timeout 120 --retries 3 "torch==$TorchVersion" "torchvision==$TorchVisionVersion" --index-url "https://download.pytorch.org/whl/$CudaIndex"
if ($LASTEXITCODE -ne 0) { throw "CUDA PyTorch installation failed." }

$Missing = & $VenvPython -c "import importlib.util as u; mods=['numpy','scipy','sklearn','networkx','pandas','yaml','tqdm','torch_geometric']; print(' '.join(m for m in mods if u.find_spec(m) is None))"
if ($Missing) {
    & $VenvPython -m pip install --timeout 120 --retries 3 -r (Join-Path $RepoRoot "requirements.txt")
    if ($LASTEXITCODE -ne 0) { throw "Scientific dependency installation failed: $Missing" }
}
& $VenvPython -m pip install --no-build-isolation --no-deps -e $RepoRoot
if ($LASTEXITCODE -ne 0) { throw "Editable project installation failed." }
& $VenvPython -c "import torch; print('torch:', torch.__version__); print('CUDA build:', torch.version.cuda); print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE')"
& $VenvPython -c "import torch; raise SystemExit(0 if torch.cuda.is_available() else 1)"
if ($LASTEXITCODE -ne 0) {
    throw "CUDA PyTorch verification failed. Do not run experiments until this is fixed."
}

Write-Host "Environment ready. Next: .\download_datasets.ps1"

