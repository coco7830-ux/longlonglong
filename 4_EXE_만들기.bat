@echo off
cd /d "%~dp0"
title 롱롱이 vs 나 v16.0 - 단독 EXE 프로그램 빌드
echo ========================================================
echo   [롱롱이 vs 나 v16.0] 단독 실행 파일(.exe)을 빌드합니다...
echo ========================================================
echo.
set "PY_CMD=python"
python --version >nul 2>&1
if errorlevel 1 set "PY_CMD=py"

%PY_CMD% -m pip install pyinstaller
echo EXE 빌드를 시작합니다 (1~2분 소요)...
%PY_CMD% -m PyInstaller --noconfirm --onefile --windowed --name "롱롱이vs나" --icon "static\favicon.ico" --add-data "templates;templates" --add-data "static;static" --hidden-import "cloud_sync" --hidden-import "webview" --hidden-import "pystray" --hidden-import "pystray._win32" --hidden-import "PIL" --hidden-import "PIL._tkinter_finder" desktop_app.py
echo.
if errorlevel 1 (
    echo [오류] EXE 빌드 중 문제가 발생했습니다.
) else (
    copy /Y "dist\롱롱이vs나.exe" "%~dp0롱롱이vs나.exe" >nul 2>&1
    echo ========================================================
    echo   빌드 완료! 현재 폴더에 '롱롱이vs나.exe'가 생성되었습니다.
    echo   (기존 battle.db와 같은 폴더에 두고 더블클릭하면 바로 실행됩니다)
    echo ========================================================
)
echo.
pause
