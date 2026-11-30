$ErrorActionPreference = 'Stop'
$pythonExe = Join-Path $PSScriptRoot '.venv/Scripts/python.exe'
if (-not (Test-Path -LiteralPath $pythonExe)) {
    throw 'Create the venv first: python -m venv .venv; then install requirements.txt.'
}
& $pythonExe -m streamlit run (Join-Path $PSScriptRoot 'streamlit_app.py') --server.address 127.0.0.1 --server.port 8501 --browser.gatherUsageStats false
