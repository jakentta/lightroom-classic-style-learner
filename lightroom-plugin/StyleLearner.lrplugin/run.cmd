@echo off
rem Started by the Lightroom plugin: reads the listed photos and writes the answer.
rem %1 is the list of photos, %2 the answer file, %3 camera-level or nothing.
rem The project is two folders up.
cd /d "%~dp0..\.."
".venv\Scripts\python.exe" -m style_learner.plugin_bridge %1 %2 %3 >> "reports\plugin-tool-log.txt" 2>&1
