@echo off
chcp 65001 >nul
cd /d "%~dp0"
if exist "%USERPROFILE%\.local\bin\uv.exe" set "PATH=%PATH%;%USERPROFILE%\.local\bin"
title AI Bench Spark
echo.
echo   AI Bench Spark - dang khoi dong / starting...
echo.
echo   [1/3] Kiem tra moi truong Python (lan dau co the mat vai phut) / Checking the Python environment...
uv sync --inexact
if errorlevel 1 (
  echo.
  echo   X Khong chuan bi duoc moi truong Python. Kiem tra ket noi internet roi chay lai.
  echo     Could not prepare the Python environment. Check the internet connection and try again.
  pause
  exit /b 1
)
echo         OK
uv run --no-sync python -m aibench serve --open
if errorlevel 1 pause
