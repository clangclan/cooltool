@echo off
rem Creates .venv next to this file and installs cooltool + dependencies (Python 3.11-3.13, 64-bit).
rem If Python 3.11-3.13 is missing, automatically installs official Python 3.13 via winget when available.
cd /d "%~dp0"
set PY=
call :find_py
if not defined PY (
  where winget >nul 2>nul && (
    echo Python 3.11-3.13 was not found. Installing official Python 3.13 via winget...
    winget install --id Python.Python.3.13 -e --scope user --accept-package-agreements --accept-source-agreements
    call :find_py
  )
)
if not defined PY (
  echo Python 3.11-3.13 ^(64-bit^) was not found. Please install Python 3.13 from https://www.python.org/downloads/
  goto :fail
)
echo Using Python: %PY%
if exist .venv\Scripts\python.exe (
  .venv\Scripts\python.exe -c "import sys; sys.exit(0 if (3,11) <= sys.version_info[:2] <= (3,13) else 1)" || (
    echo The existing .venv uses an unsupported Python version. Delete .venv and run install.bat again.
    goto :fail
  )
) else (
  %PY% -m venv .venv || goto :fail
)
.venv\Scripts\python.exe -m pip install --upgrade pip || goto :fail
if exist pyproject.toml (
  .venv\Scripts\python.exe -m pip install -e . || goto :fail
) else (
  .venv\Scripts\python.exe -m pip install -r requirements.txt || goto :fail
)
if not exist examples\example_chamber.stl if exist examples\make_example.py (
  .venv\Scripts\python.exe examples\make_example.py examples\example_chamber.stl
)
echo.
echo Install finished. Start the GUI with run.bat
pause
exit /b 0

:find_py
set PY=
where py >nul 2>nul && for %%V in (3.13 3.12 3.11) do (
  if not defined PY (py -%%V -c "" >nul 2>nul && set "PY=py -%%V")
)
if not defined PY (
  python -c "import sys; sys.exit(0 if (3,11) <= sys.version_info[:2] <= (3,13) else 1)" >nul 2>nul && set "PY=python"
)
if not defined PY (
  for %%V in (313 312 311) do (
    if not defined PY if exist "%LOCALAPPDATA%\Programs\Python\Python%%V\python.exe" set "PY="%LOCALAPPDATA%\Programs\Python\Python%%V\python.exe""
  )
)
exit /b 0

:fail
echo.
echo Install FAILED - see the messages above.
pause
exit /b 1
