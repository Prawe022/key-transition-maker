$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$PythonExe = Join-Path $ProjectRoot ".venv\Scripts\python.exe"

if (-not (Test-Path -LiteralPath $PythonExe)) {
    if (Get-Command py -ErrorAction SilentlyContinue) {
        & py -3.13 -m venv (Join-Path $ProjectRoot ".venv")
    }
    else {
        python -m venv (Join-Path $ProjectRoot ".venv")
    }
}

& $PythonExe -m pip install --upgrade pip
& $PythonExe -m pip install -r (Join-Path $ProjectRoot "requirements.txt")

$ModelPath = Join-Path $ProjectRoot "models\skyseg_fp16.onnx"
if (-not (Test-Path -LiteralPath $ModelPath)) {
    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $ModelPath) | Out-Null
    curl.exe -L --retry 5 --retry-delay 3 `
        --output $ModelPath `
        "https://huggingface.co/voyagerfromeast/skyseg/resolve/main/skyseg_fp16.onnx"
}

$ExpectedHash = "74D87F4A69378A610A6BE662F859C38CFBDFDD75FF74BBFC54842965ED6FC9F7"
$ActualHash = (Get-FileHash -Algorithm SHA256 -LiteralPath $ModelPath).Hash
if ($ActualHash -ne $ExpectedHash) {
    throw "模型文件校验失败。期望 $ExpectedHash，实际 $ActualHash"
}

Push-Location $ProjectRoot
try {
    & $PythonExe -m pytest -q
    & $PythonExe -m PyInstaller --noconfirm --clean "KeyTransitionMaker.spec"
    $DistRoot = Join-Path $ProjectRoot "dist\钥匙转场制作"
    Copy-Item -LiteralPath (Join-Path $ProjectRoot "使用说明.txt") -Destination $DistRoot -Force
    Copy-Item -LiteralPath (Join-Path $ProjectRoot "README.md") -Destination $DistRoot -Force
}
finally {
    Pop-Location
}
