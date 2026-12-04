@echo off
setlocal
if defined ADL_PYTHON goto custom
if exist "%~dp0.venv\Scripts\python.exe" goto existing
for %%V in (3.11 3.12 3.10) do (
    py -%%V -c "import sys" >nul 2>&1
    if not errorlevel 1 (
        set "ADL_VERSION=%%V"
        goto launcher
    )
)
python -B "%~dp0launch_platform.py" %*
goto finished

:custom
"%ADL_PYTHON%" -B "%~dp0launch_platform.py" %*
goto finished

:existing
"%~dp0.venv\Scripts\python.exe" -B "%~dp0launch_platform.py" %*
goto finished

:launcher
py -%ADL_VERSION% -B "%~dp0launch_platform.py" %*

:finished
if not errorlevel 1 exit /b 0
if "%~1"=="" pause
exit /b 1
