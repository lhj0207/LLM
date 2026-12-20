param(
    [string]$Python,
    [string]$TorchIndex
)

$ErrorActionPreference = "Stop"
$workspace = Split-Path -Parent $PSScriptRoot
$venv = Join-Path $workspace ".venv"
$experimentPython = Join-Path $venv "Scripts\python.exe"
$requirements = Join-Path $PSScriptRoot "requirements.txt"

if (-not (Test-Path -LiteralPath $experimentPython)) {
    if ($Python) {
        & $Python -m venv $venv
    } else {
        & py -3.11 -m venv $venv
    }
    if ($LASTEXITCODE -ne 0) { throw "Virtual environment creation failed." }
}
if ($TorchIndex) {
    & $experimentPython -m pip --disable-pip-version-check install --index-url $TorchIndex "torch>=2.6,<3"
    if ($LASTEXITCODE -ne 0) { throw "PyTorch installation failed." }
}
& $experimentPython -m pip --disable-pip-version-check install -r $requirements
if ($LASTEXITCODE -ne 0) { throw "Dependency installation failed." }
