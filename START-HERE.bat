@echo off
rem PolyStrata for Windows: the first run installs everything and starts the model; later runs just start it.
rem Needs only an NVIDIA or AMD graphics driver. Python is installed for your user account if it is missing (no admin needed).
setlocal
rem Python reads and writes text as UTF-8, not in the Windows code page (cp1251, cp866, ...): a folder or user name with Cyrillic or other letters stays intact (#3202).
set "PYTHONUTF8=1"
title PolyStrata
cd /d "%~dp0"
rem the Terminal's sources and everything setup writes live in terminal\ (0.2.16 layout); an older clone's .venv moves there once
if exist "terminal\setup.py" (
  if not exist "terminal\.venv" if exist ".venv\Scripts\python.exe" move ".venv" "terminal\.venv" >nul
  cd /d "%~dp0terminal"
)
rem A bundled Python runtime (the python\ folder of the terminal archive) is used when it is there: nothing to find,
rem install or download. (START-HERE.bat --setup, --update)
if exist "python\python.exe" goto bundled
if exist ".venv\Scripts\python.exe" goto run

call :findpy
if defined PY goto venv
echo.
echo  Python 3.10 or newer is not installed. Installing Python 3.12 for your user account ...
where winget >nul 2>nul
if errorlevel 1 goto pyorg
winget install -e --id Python.Python.3.12 --scope user --silent --source winget --accept-package-agreements --accept-source-agreements --disable-interactivity
call :findpy
if defined PY goto venv
:pyorg
echo  Downloading and verifying the Python installer from python.org ...
powershell -NoProfile -ExecutionPolicy Bypass -Command "$ErrorActionPreference='Stop'; $ProgressPreference='SilentlyContinue'; [Net.ServicePointManager]::SecurityProtocol=[Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12; $url='https://www.python.org/ftp/python/3.12.10/python-3.12.10-amd64.exe'; $want='67b5635e80ea51072b87941312d00ec8927c4db9ba18938f7ad2d27b328b95fb'; $dir=Join-Path ([IO.Path]::GetTempPath()) ('strata-python-' + [IO.Path]::GetRandomFileName()); [void](New-Item -ItemType Directory -Path $dir -ErrorAction Stop); try { $exe=Join-Path $dir 'python-3.12.10-amd64.exe'; Invoke-WebRequest -UseBasicParsing -Uri $url -OutFile $exe -ErrorAction Stop; $got=(Get-FileHash -Algorithm SHA256 -LiteralPath $exe -ErrorAction Stop).Hash.ToLowerInvariant(); if ($got -ne $want) { [Console]::Error.WriteLine(('Python installer SHA-256 mismatch (got ' + $got + ', expected ' + $want + '). Aborting.')); exit 1 }; $p=Start-Process -FilePath $exe -ArgumentList '/quiet','InstallAllUsers=0','PrependPath=1','Include_launcher=1','Include_test=0' -Wait -PassThru -ErrorAction Stop; if ($p.ExitCode -ne 0) { exit $p.ExitCode } } finally { Remove-Item -LiteralPath $dir -Recurse -Force -ErrorAction SilentlyContinue }"
if errorlevel 1 goto pyfail
call :findpy
if defined PY goto venv
:pyfail
echo.
echo  Python could not be installed automatically.
echo  Install 64-bit Python 3.12 from https://www.python.org/downloads/ ("Add python.exe to PATH"),
echo  then double-click START-HERE.bat again.
pause
exit /b 1

:venv
rem a private environment inside this folder, so nothing is installed into the system Python
%PY% -m venv .venv
if exist ".venv\Scripts\python.exe" goto run
echo  Could not create the Python environment in .venv
pause
exit /b 1

:bundled
set "PYTHONNOUSERSITE=1"
set "PYTHONHOME="
set "PYTHONPATH="
rem one block, read before it runs: setup.py --update pulls the newest code, which can change this very file
(
  "python\python.exe" setup.py %*
  if errorlevel 1 (
    call set "_STRATA_RC=%%ERRORLEVEL%%"
    pause
    setlocal EnableDelayedExpansion
    exit /b !_STRATA_RC!
  ) else (
    exit /b 0
  )
)

:run
rem one block, read before it runs: setup.py --update pulls the newest code, which can change this very file
(
  ".venv\Scripts\python.exe" setup.py %*
  if errorlevel 1 (
    call set "_STRATA_RC=%%ERRORLEVEL%%"
    pause
    setlocal EnableDelayedExpansion
    exit /b !_STRATA_RC!
  ) else (
    exit /b 0
  )
)

:findpy
rem the py launcher first, then python on PATH (not the Microsoft Store stub), then the usual per-user folders
set "PY="
py -3 -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) and sys.maxsize > 2**32 else 1)" >nul 2>nul
if not errorlevel 1 set "PY=py -3" & goto :eof
python -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) and sys.maxsize > 2**32 else 1)" >nul 2>nul
if not errorlevel 1 set "PY=python" & goto :eof
for %%V in (313 312 311 310) do if exist "%LOCALAPPDATA%\Programs\Python\Python%%V\python.exe" set "PY="%LOCALAPPDATA%\Programs\Python\Python%%V\python.exe"" & goto :eof
goto :eof
