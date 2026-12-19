@echo off
setlocal
pushd "%~dp0.." || exit /b 1
if not exist "src/probe_baseline_pd.py" exit /b 2
python -m venv .venv || exit /b 1
.venv\Scripts\python.exe -m pip install torch==2.6.0+cu126 --index-url https://download.pytorch.org/whl/cu126 || exit /b 1
.venv\Scripts\python.exe -m pip install -r requirements.txt || exit /b 1
.venv\Scripts\python.exe -m pip check || exit /b 1
popd
exit /b 0
