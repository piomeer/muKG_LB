@echo off
setlocal EnableExtensions
chcp 65001 >nul
cd /d "%~dp0"

set "PY_CMD="
where py >nul 2>&1
if %ERRORLEVEL%==0 (
    py -3 --version >nul 2>&1
    if %ERRORLEVEL%==0 set "PY_CMD=py -3"
)
if not defined PY_CMD (
    where python >nul 2>&1
    if %ERRORLEVEL%==0 set "PY_CMD=python"
)

if not defined PY_CMD (
    echo [ERROR] Python 3.10+ が見つかりません。
    echo Python をインストールし、PATH に追加してから再実行してください。
    if "%~1"=="" pause
    exit /b 1
)

%PY_CMD% -c "import torch, numpy" >nul 2>&1
if not %ERRORLEVEL%==0 (
    echo [ERROR] torch または numpy が未インストールです。
    echo 以下のコマンドで導入できます（CPU版 PyTorch の例）:
    echo   %PY_CMD% -m pip install torch --index-url https://download.pytorch.org/whl/cpu
    echo   %PY_CMD% -m pip install numpy
    if "%~1"=="" pause
    exit /b 1
)

%PY_CMD% "%~dp0demo.py" %*
set "EXIT_CODE=%ERRORLEVEL%"

if "%~1"=="" (
    echo.
    pause
)
exit /b %EXIT_CODE%
