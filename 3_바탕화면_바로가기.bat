@echo off
cd /d "%~dp0"
title 롱롱이 vs 나 - 바탕화면 앱 아이콘 만들기
echo ========================================================
echo   [롱롱이 vs 나 v16.6] 바탕화면 앱 아이콘을 생성합니다...
echo ========================================================
echo.
set "VBS=%~dp0롱롱이vs나_앱실행.vbs"
set "WORKDIR=%~dp0"
set "ICON=%~dp0static\favicon.ico"
powershell -NoProfile -ExecutionPolicy Bypass -Command "$ws = New-Object -ComObject WScript.Shell; $desk = [Environment]::GetFolderPath('Desktop'); $sc = $ws.CreateShortcut((Join-Path $desk '롱롱이 vs 나.lnk')); $sc.TargetPath = 'wscript.exe'; $sc.Arguments = '//nologo "' + $env:VBS + '"'; $sc.WorkingDirectory = $env:WORKDIR; $sc.IconLocation = $env:ICON; $sc.Description = '롱롱이 vs 나 한국주식 가상투자 대결 앱'; $sc.Save()"
if errorlevel 1 (
    echo [오류] 바탕화면 아이콘 생성 중 문제가 발생했습니다.
) else (
    echo [완료] 바탕화면에 '롱롱이 vs 나' 앱 아이콘이 생성되었습니다!
    echo 이제 까만 CMD 창 없이 진짜 어플처럼 바로 실행됩니다.
)
echo.
pause
