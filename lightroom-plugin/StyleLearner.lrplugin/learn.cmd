@echo off
rem Started by the plugin, in a window of its own: closes Lightroom and learns again.
rem The project is two folders up.
title Style Learner
cd /d "%~dp0..\.."
".venv\Scripts\python.exe" -m style_learner.learn_now
echo.
echo You can close this window.
pause >nul
exit
