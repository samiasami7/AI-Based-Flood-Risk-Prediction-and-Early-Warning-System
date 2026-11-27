@echo off
title Bangladesh Rainfall Prediction System
cd /d "%~dp0"
echo ==========================================
echo Bangladesh Rainfall Prediction System
echo ==========================================
where py >nul 2>nul
if errorlevel 1 (
  echo Python was not found. Install Python 3.11 and tick "Add Python to PATH".
  pause
  exit /b 1
)
echo Installing required packages (first run may take a few minutes)...
py -m pip install -r requirements.txt
if errorlevel 1 (
  echo Package installation failed. Check your internet connection and Python installation.
  pause
  exit /b 1
)
echo Starting dashboard...
py -m streamlit run app.py
pause
