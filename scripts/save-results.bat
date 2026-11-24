@echo off
chcp 65001 >nul
REM ===========================================================================
REM  save-results.bat — บันทึกผลการทดลองขึ้น GitHub
REM
REM  ทำไมต้องมีไฟล์นี้
REM  --------------------------------------------------------------------
REM  ผลการทดลองทั้งหมดอยู่ใน db\ysc.sqlite ไฟล์เดียว ซึ่ง git push ปกติ
REM  ไม่ได้ส่งขึ้นไป (ต้องสั่ง git add เอง) ผลคือการคำนวณหลายร้อย CPU-hours
REM  อาจไม่มีสำเนาอยู่ที่ไหนเลยนอกจากเครื่องเดียว
REM
REM  ไฟล์นี้รวมขั้นตอนทั้งหมดไว้ ดับเบิลคลิกหรือพิมพ์ชื่อไฟล์ก็ทำงาน
REM
REM  วิธีใช้
REM    scripts\save-results.bat
REM    scripts\save-results.bat "ข้อความอธิบายเพิ่มเติม"
REM ===========================================================================

setlocal

cd /d "%~dp0\.."

echo ======================================================================
echo  บันทึกผลการทดลองขึ้น GitHub
echo ======================================================================
echo.

if not exist "db\ysc.sqlite" (
    echo [หยุด] ไม่พบ db\ysc.sqlite
    echo        ต้องรันจากโฟลเดอร์ repo และต้องมีฐานข้อมูลอยู่แล้ว
    goto :end
)

for %%F in ("db\ysc.sqlite") do set SIZE=%%~zF
set /a SIZE_MB=%SIZE%/1048576
echo ขนาดฐานข้อมูล: %SIZE_MB% MB

if %SIZE_MB% GTR 90 (
    echo.
    echo [หยุด] ไฟล์ใหญ่เกิน 90 MB ซึ่งใกล้ขีดจำกัด 100 MB ของ GitHub
    echo        บีบไฟล์ก่อนด้วยคำสั่งนี้ แล้วรันใหม่
    echo          python -c "import sqlite3; sqlite3.connect('db/ysc.sqlite').execute('VACUUM')"
    goto :end
)

echo.
echo [1/4] ตรวจว่าโค้ดยังทำงานได้
call python -m pytest -q
if errorlevel 1 (
    echo.
    echo [หยุด] มีเทสต์ไม่ผ่าน — ไม่ควรบันทึกผลตอนที่โค้ดยังมีปัญหา
    goto :end
)

echo.
echo [2/4] เพิ่มไฟล์ผลการทดลอง
git add db/ysc.sqlite
git add data/processed/*.json 2>nul
git add data/processed/*.csv 2>nul
git add VERSION README.md docs 2>nul

git diff --cached --quiet
if not errorlevel 1 (
    echo        ไม่มีอะไรเปลี่ยนแปลงตั้งแต่ครั้งที่แล้ว
    goto :end
)

echo.
echo [3/4] บันทึก
set MSG=%~1
if "%MSG%"=="" set MSG=บันทึกผลการทดลอง

for /f "tokens=1-3 delims=/ " %%a in ("%DATE%") do set TODAY=%%c-%%a-%%b
git commit -q -m "ข้อมูล: %MSG% (%TODAY%)"

echo.
echo [4/4] ส่งขึ้น GitHub
git push
if errorlevel 1 (
    echo.
    echo [หยุด] push ไม่สำเร็จ — ลองใหม่อีกครั้ง หรือเช็กการเชื่อมต่อเน็ต
    goto :end
)

echo.
echo ======================================================================
echo  เรียบร้อย ผลการทดลองมีสำเนาบน GitHub แล้ว
echo ======================================================================

:end
echo.
pause
endlocal
