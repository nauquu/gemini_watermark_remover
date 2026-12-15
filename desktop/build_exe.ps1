# Build standalone Windows xoa_logo.exe (requires uv)
$ErrorActionPreference = "Stop"
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$buildTmp = Join-Path $env:TEMP "xoa_logo_exe_build"
New-Item -ItemType Directory -Path $buildTmp -Force | Out-Null

if (-not (Test-Path "$buildTmp\.venv\Scripts\python.exe")) {
  uv venv --python 3.12 "$buildTmp\.venv"
}
uv pip install --python "$buildTmp\.venv\Scripts\python.exe" onnxruntime numpy pillow opencv-python-headless pyinstaller

& "$buildTmp\.venv\Scripts\pyinstaller.exe" --onefile --console --noconfirm --clean `
  --name xoa_logo `
  --collect-binaries onnxruntime `
  --hidden-import tkinter --hidden-import tkinter.filedialog `
  --distpath "$here\dist" `
  --workpath "$buildTmp\work" `
  --specpath "$buildTmp" `
  "$here\xoa_logo_app.py"

Write-Output "Build xong: $here\dist\xoa_logo.exe"
Write-Output "Dat file lama_fp32.onnx (~198 MB) canh xoa_logo.exe khi su dung."
