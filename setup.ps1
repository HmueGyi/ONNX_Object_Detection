param(
    [Parameter(Position = 0)]
    [ValidateSet("venv", "conda")]
    [string]$EnvType = "venv",

    [Parameter(Position = 1)]
    [ValidateSet("gpu", "cpu")]
    [string]$Runtime = "gpu",

    [string]$CondaEnvName = $(if ($env:CONDA_ENV_NAME) { $env:CONDA_ENV_NAME } else { "object-detect-env" }),
    [string]$VenvDir = $(if ($env:VENV_DIR) { $env:VENV_DIR } else { "object-detect-env" }),
    [string]$PythonVersion = $(if ($env:PYTHON_VERSION) { $env:PYTHON_VERSION } else { "3.10" }),
    [string]$PythonCmd = $env:PYTHON_CMD,
    [switch]$Help
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

function Show-Usage {
    @"
Usage:
  .\setup.ps1 [venv|conda] [gpu|cpu]

Examples:
  .\setup.ps1 venv gpu
  .\setup.ps1 conda cpu
  .\setup.ps1 -EnvType conda -Runtime gpu -CondaEnvName object-detect-env

Options:
  -EnvType <venv|conda>        Environment type (default: venv)
  -Runtime <gpu|cpu>           Runtime package variant (default: gpu)
  -CondaEnvName <name>         Conda env name (default: object-detect-env)
  -VenvDir <path>              venv directory (default: object-detect-env)
  -PythonVersion <ver>         Python version for conda env (default: 3.10)
  -PythonCmd <cmd>             Python command for venv creation (python/python3)
  -Help                        Show help and exit
"@ | Write-Host
}

if ($Help) {
    Show-Usage
    exit 0
}

$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $RepoRoot

function Write-Info {
    param([string]$Message)
    Write-Host "[INFO] $Message"
}

function Fail {
    param([string]$Message)
    throw $Message
}

function Test-CommandExists {
    param([string]$CommandName)
    return [bool](Get-Command $CommandName -ErrorAction SilentlyContinue)
}

function Resolve-PythonCommand {
    if ($PythonCmd) {
        if (Test-CommandExists $PythonCmd) { return $PythonCmd }
        Fail "PYTHON_CMD '$PythonCmd' not found in PATH."
    }

    if (Test-CommandExists "python") { return "python" }
    if (Test-CommandExists "python3") { return "python3" }

    Fail "python/python3 not found in PATH."
}

function Invoke-Pip {
    param(
        [string]$PythonExe,
        [string[]]$PipArgs
    )

    & $PythonExe -m pip @PipArgs
    if ($LASTEXITCODE -ne 0) {
        Fail "pip command failed: $($PipArgs -join ' ')"
    }
}

function Invoke-CondaPython {
    param([string[]]$PythonArgs)

    conda run -n $CondaEnvName python @PythonArgs
    if ($LASTEXITCODE -ne 0) {
        Fail "conda run failed: python $($PythonArgs -join ' ')"
    }
}

function Install-CommonPackages {
    param([string]$PythonExe)

    Invoke-Pip -PythonExe $PythonExe -PipArgs @("install", "--upgrade", "pip", "setuptools", "wheel")
    Invoke-Pip -PythonExe $PythonExe -PipArgs @("install", "-r", "requirements.txt")
}

function Set-RuntimeVariantVenv {
    param([string]$PythonExe)

    if ($Runtime -eq "cpu") {
        Write-Info "Configuring CPU runtime (onnxruntime)"
        & $PythonExe -m pip uninstall -y onnxruntime-gpu *> $null
        Invoke-Pip -PythonExe $PythonExe -PipArgs @("install", "--upgrade", "onnxruntime")
    }
    else {
        Write-Info "Configuring GPU runtime (onnxruntime-gpu)"
        & $PythonExe -m pip uninstall -y onnxruntime *> $null
        Invoke-Pip -PythonExe $PythonExe -PipArgs @("install", "--upgrade", "onnxruntime-gpu")
    }
}

function Set-RuntimeVariantConda {
    if ($Runtime -eq "cpu") {
        Write-Info "Configuring CPU runtime (onnxruntime)"
        conda run -n $CondaEnvName python -m pip uninstall -y onnxruntime-gpu *> $null
        Invoke-CondaPython -PythonArgs @("-m", "pip", "install", "--upgrade", "onnxruntime")
    }
    else {
        Write-Info "Configuring GPU runtime (onnxruntime-gpu)"
        conda run -n $CondaEnvName python -m pip uninstall -y onnxruntime *> $null
        Invoke-CondaPython -PythonArgs @("-m", "pip", "install", "--upgrade", "onnxruntime-gpu")
    }
}

function Setup-Venv {
    $python = Resolve-PythonCommand
    Write-Info "Using Python command: $python"

    $venvConfig = Join-Path $VenvDir "pyvenv.cfg"
    if (Test-Path $venvConfig) {
        Write-Info "Reusing venv: $VenvDir"
    }
    else {
        Write-Info "Creating venv: $VenvDir"
        & $python -m venv $VenvDir
        if ($LASTEXITCODE -ne 0) {
            Fail "Failed to create venv at '$VenvDir'."
        }
    }

    $venvPython = Join-Path (Join-Path $RepoRoot $VenvDir) "Scripts\python.exe"
    if (-not (Test-Path $venvPython)) {
        Fail "Python executable not found at '$venvPython'."
    }

    Install-CommonPackages -PythonExe $venvPython
    Set-RuntimeVariantVenv -PythonExe $venvPython

    $activatePath = Join-Path $VenvDir "Scripts\Activate.ps1"
    Write-Host "[DONE] Environment ready (venv)."
    Write-Host "Activate with: $activatePath"
}

function Setup-Conda {
    if (-not (Test-CommandExists "conda")) {
        Fail "conda not found in PATH."
    }

    conda run -n $CondaEnvName python -V *> $null
    if ($LASTEXITCODE -eq 0) {
        Write-Info "Reusing conda env: $CondaEnvName"
    }
    else {
        Write-Info "Creating conda env: $CondaEnvName (python=$PythonVersion)"
        conda create -n $CondaEnvName "python=$PythonVersion" -y
        if ($LASTEXITCODE -ne 0) {
            Fail "Failed to create conda environment '$CondaEnvName'."
        }
    }

    Invoke-CondaPython -PythonArgs @("-m", "pip", "install", "--upgrade", "pip", "setuptools", "wheel")
    Invoke-CondaPython -PythonArgs @("-m", "pip", "install", "-r", "requirements.txt")
    Set-RuntimeVariantConda

    Write-Host "[DONE] Environment ready (conda)."
    Write-Host "Activate with: conda activate $CondaEnvName"
}

if (-not (Test-Path (Join-Path $RepoRoot "requirements.txt"))) {
    Fail "requirements.txt not found at '$RepoRoot'."
}

if ($EnvType -eq "venv") {
    Setup-Venv
}
else {
    Setup-Conda
}
