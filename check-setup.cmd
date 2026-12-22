@echo off
rem Double-click this file to check the setup. It only looks, it changes nothing.
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -m style_learner.check_setup
) else (
    py -3 -m style_learner.check_setup
)
echo.
pause
