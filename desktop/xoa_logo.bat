@echo off
chcp 65001 >nul
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
set "PY=C:\Users\Vu Quan\.gemini\antigravity\scratch\xoa_logo_env\Scripts\python.exe"
set "SCRIPT=C:\Users\Vu Quan\Downloads\xoa_logo.py"

if "%~1"=="" (
  echo Keo tha anh hoac thu muc anh vao file nay de tu dong xoa logo.
  pause
  exit /b
)

:loop
if "%~1"=="" goto done
if exist "%~1\" (
  "%PY%" "%SCRIPT%" "%~1" -o "%~1\sach"
) else (
  "%PY%" "%SCRIPT%" "%~1"
)
shift
goto loop

:done
echo.
echo Hoan tat!
pause
