@echo off
cd /d "%~dp0"
title 롱롱이 vs 나 v16.0 - 데스크톱 앱 설치
echo ========================================================
echo   [롱롱이 vs 나 v16.0] 한국주식 가상투자 대결 앱 설치
echo ========================================================
echo.

set "PY_CMD="
python --version >nul 2>&1
if not errorlevel 1 set "PY_CMD=python"
if "%PY_CMD%"=="" (
    py --version >nul 2>&1
    if not errorlevel 1 set "PY_CMD=py"
)

if "%PY_CMD%"=="" (
    echo [오류] Python이 설치되어 있지 않거나 PATH에 등록되지 않았습니다.
    echo https://www.python.org/downloads/ 에서 Python 설치 시
    echo 'Add Python to PATH' 옵션을 꼭 체크해 주세요.
    pause
    exit /b 1
)

echo [1/2] 필수 주식 분석 라이브러리를 설치합니다...
%PY_CMD% -m pip install --upgrade pip
%PY_CMD% -m pip install flask pandas numpy requests beautifulsoup4
if errorlevel 1 (
    echo [오류] 필수 라이브러리 설치 중 문제가 발생했습니다.
    pause
    exit /b 1
)

echo.
echo [2/2] 네이티브 데스크톱 창(pywebview) 및 트레이 아이콘(pystray)을 설치합니다...
%PY_CMD% -m pip install pywebview pystray pillow
if errorlevel 1 (
    echo [안내] 일부 데스크톱 패키지가 건너뛰어졌지만, 단독 앱 창 모드로 정상 실행됩니다.
)

echo.
echo ========================================================
echo   설치 완료!
echo   - 앱 실행: '2_실행.bat' 또는 '롱롱이vs나_앱실행.vbs' 더블클릭
echo   - 바탕화면 아이콘 만들기: '3_바탕화면_바로가기.bat' 더블클릭
echo   - 단일 EXE 파일 만들기(선택): '4_EXE_만들기.bat' 더블클릭
echo ========================================================
pause
