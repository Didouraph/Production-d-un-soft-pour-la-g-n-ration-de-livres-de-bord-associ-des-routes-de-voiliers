@echo off
setlocal

set "ROOT=%~dp0"
set "PYTHON_EXE=%ROOT%.venv312\Scripts\python.exe"
set "PARAM_FILE=%ROOT%#4\params.dat"

if not exist "%PYTHON_EXE%" set "PYTHON_EXE=python"

pushd "%ROOT%"
"%PYTHON_EXE%" "%ROOT%main.py" "%PARAM_FILE%"
set "EXIT_CODE=%ERRORLEVEL%"
popd

exit /b %EXIT_CODE%