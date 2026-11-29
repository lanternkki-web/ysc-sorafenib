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
REM  เก็บอะไรบ้าง: ฐานข้อมูล, data\processed, figures (รูป + dashboard),
REM  VERSION, README.md และ docs
REM  🔴 figures ถูกลืมไว้ตอนแรก ทำให้รูปที่ใช้ทำโปสเตอร์ไม่ขึ้น GitHub
REM     ทั้งที่เป็นผลการทดลองเหมือนกัน
REM
REM  วิธีใช้ (รันจากโฟลเดอร์ repo)
REM    scripts\save-results.bat
REM    scripts\save-results.bat "ข้อความอธิบายเพิ่มเติม"
REM ===========================================================================

setlocal

REM ย้ายไปโฟลเดอร์ repo เสมอ ไม่ว่าจะเรียกจากที่ไหน
REM %~dp0 ลงท้ายด้วย \ อยู่แล้ว จึงต่อ .. ได้ตรง ๆ ไม่ต้องใส่ \ อีก
cd /d "%~dp0.."

echo ======================================================================
echo  บันทึกผลการทดลองขึ้น GitHub
echo ======================================================================
echo.
echo โฟลเดอร์: %CD%
echo.

if not exist "db\ysc.sqlite" (
    echo [หยุด] ไม่พบ db\ysc.sqlite
    echo        ต้องมีฐานข้อมูลก่อนจึงจะบันทึกผลได้
    goto :end
)

for %%F in ("db\ysc.sqlite") do set /a SIZE_MB=%%~zF/1048576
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
    echo [หยุด] มีเทสต์ไม่ผ่าน ไม่ควรบันทึกผลตอนที่โค้ดยังมีปัญหา
    goto :end
)

echo.
echo [2/4] เพิ่มไฟล์ผลการทดลอง
REM -f เพราะ .gitignore กันไฟล์ฐานข้อมูลไว้เป็นค่าเริ่มต้น
REM การต้องพิมพ์ -f ทำให้การบันทึกผลเป็นการจงใจเสมอ ไม่ใช่เผลอ
git add -f db/ysc.sqlite
if exist "data\processed" git add data/processed
REM รูปกับ dashboard ก็เป็นผลการทดลอง ไม่ใช่ไฟล์ชั่วคราว
REM ถ้าไม่เก็บ รูปที่ใช้ทำโปสเตอร์จะมีอยู่แค่ในเครื่องเดียว
if exist "figures" git add figures
git add VERSION README.md docs

git diff --cached --quiet
if not errorlevel 1 (
    echo        ไม่มีอะไรเปลี่ยนแปลงตั้งแต่ครั้งที่แล้ว ไม่ต้องบันทึกซ้ำ
    goto :end
)

echo.
echo [3/4] บันทึก
set "MSG=%~1"
if "%MSG%"=="" set "MSG=บันทึกผลการทดลอง"
git commit -q -m "ข้อมูล: %MSG%"
if errorlevel 1 (
    echo.
    echo [หยุด] commit ไม่สำเร็จ
    goto :end
)

echo.
echo [4/4] ส่งขึ้น GitHub
git push
if errorlevel 1 (
    echo.
    echo [หยุด] push ไม่สำเร็จ เช็กการเชื่อมต่อเน็ตแล้วลองใหม่
    echo        งานที่ commit ไว้ยังอยู่ ไม่ได้หายไปไหน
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
