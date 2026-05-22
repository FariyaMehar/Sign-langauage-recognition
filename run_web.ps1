Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$pythonExe = "C:/Users/S.A COMPUTER/anaconda3/python.exe"
$projectDir = "C:/Users/S.A COMPUTER/Sign-Cursor"

Set-Location $projectDir
& $pythonExe -m pip install -r "requirements.txt"
& $pythonExe -m streamlit run "web_app.py"
