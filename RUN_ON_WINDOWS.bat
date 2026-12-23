@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"

echo ==============================================
echo   Arabic Intelligence NLP - Windows Launcher
echo   Python 3.10 compatible environment
echo ==============================================
echo.
python --version
if errorlevel 1 (
  echo Python was not found. Install Python 3.10 and enable Add Python to PATH.
  pause
  exit /b 1
)

echo.
echo Installing project dependencies pinned for this computer...
python -m pip install -r requirements.txt
if errorlevel 1 (
  echo.
  echo Dependency installation failed. Check your internet connection.
  pause
  exit /b 1
)

echo.
echo Starting the Arabic Intelligence dashboard...
echo Open http://127.0.0.1:5000 in your browser.
echo Keep this window open while using the website.
echo Press CTRL+C to stop the server.
echo.
python app.py
pause
