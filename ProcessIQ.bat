@echo off
rem Backup launcher: double-click this file to start ProcessIQ.
cd /d "%~dp0"
start "" ".venv\Scripts\pythonw.exe" launcher.py
