@echo off
setlocal
cd /d "%~dp0"
if exist "runtime\local-demo\result\index.html" goto show
if not exist ".venv\Scripts\python.exe" (
  py -3.12 -m venv .venv || goto fail
)
".venv\Scripts\python.exe" -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.8.0 || goto fail
".venv\Scripts\python.exe" -m pip install . || goto fail
".venv\Scripts\python.exe" -m raumspur demo --out runtime\local-demo || goto fail
:show
start "" "runtime\local-demo\result\index.html"
exit /b 0
:fail
echo Bitte Python 3.12, Netzwerk und freie Ausgabe pruefen. Siehe README.md.
pause
exit /b 1
