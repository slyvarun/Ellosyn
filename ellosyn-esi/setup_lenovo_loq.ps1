# Ellosyn Omni-1 — Lenovo LOQ (Windows / RTX 3050) Environment Replication Script
# Run from inside the extracted `ellosyn-esi` folder:
#   powershell -ExecutionPolicy Bypass -File .\setup_lenovo_loq.ps1

$ErrorActionPreference = "Stop"

Write-Host "=== 1. Checking Python ===" -ForegroundColor Cyan
$pyCmd = $null
if (Get-Command py -ErrorAction SilentlyContinue) {
    $py311 = & py -3.11 --version 2>$null
    if ($LASTEXITCODE -eq 0) { $pyCmd = @("py", "-3.11") }
}
if (-not $pyCmd -and (Get-Command python -ErrorAction SilentlyContinue)) {
    $pyCmd = @("python")
}
if (-not $pyCmd) {
    throw "Python 3.11 not found. Install Python 3.11.9 first and re-run."
}

$pyExe = $pyCmd[0]
$pyArgs = if ($pyCmd.Count -gt 1) { $pyCmd[1..($pyCmd.Count - 1)] } else { @() }
& $pyExe @pyArgs --version

Write-Host "`n=== 2. Creating .venv ===" -ForegroundColor Cyan
if (-not (Test-Path ".venv")) {
    & $pyExe @pyArgs -m venv .venv
}

$venvPy = ".\.venv\Scripts\python.exe"
& $venvPy -m pip install --upgrade pip setuptools wheel

Write-Host "`n=== 3. Installing PyTorch (CUDA if NVIDIA GPU detected) ===" -ForegroundColor Cyan
$hasNvidia = $null -ne (Get-Command nvidia-smi -ErrorAction SilentlyContinue)
if ($hasNvidia) {
    Write-Host "NVIDIA GPU detected -> installing CUDA 12.6 PyTorch 2.8.0..." -ForegroundColor Green
    & $venvPy -m pip install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu126
} else {
    Write-Host "No NVIDIA GPU detected -> installing CPU PyTorch 2.8.0..." -ForegroundColor Yellow
    & $venvPy -m pip install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0
}

Write-Host "`n=== 4. Installing Project Dependencies ===" -ForegroundColor Cyan
& $venvPy -m pip install -r requirements.txt

Write-Host "`n=== 5. Verifying Environment & Dataset Path ===" -ForegroundColor Cyan
& $venvPy -c "
import torch, mne, h5py, scipy, numpy, yaml, onnx, onnxruntime, openvino
print('Python / Torch:', torch.__version__, '| CUDA available:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('GPU:', torch.cuda.get_device_name(0))
print('MNE:', mne.__version__, '| OpenVINO:', openvino.__version__, '| ORT:', onnxruntime.__version__)
"

& $venvPy src/inspect_schema.py
if ($LASTEXITCODE -ne 0) {
    Write-Host "`n[Note] Place or copy your 'data/' folder next to 'ellosyn-esi/' (or inside 'ellosyn-esi/data/'), or set `$env:ELLOSYN_DATA_ROOT." -ForegroundColor Yellow
} else {
    Write-Host "`nSetup complete! Activate anytime with: .\.venv\Scripts\Activate.ps1" -ForegroundColor Green
}
