@echo off
chcp 65001 >nul
REM ===========================================================================
REM  sync.bat — ดึงโค้ดใหม่จาก GitHub โดยไม่ติดไฟล์ผลที่เพิ่งรันไว้
REM
REM  ปัญหาที่ไฟล์นี้แก้
REM  --------------------------------------------------------------------
REM  ไฟล์ผล (data\processed, figures, db) ถูกเก็บใน git โดยตั้งใจ
REM  เพื่อให้ผลการทดลองมีสำเนาบน GitHub แต่ผลข้างเคียงคือทุกครั้งที่รัน
REM  คำสั่งใด ๆ ไฟล์เหล่านี้จะถูกเขียนทับ แล้ว git pull จะถูกยกเลิกด้วย
REM
REM    error: Your local changes to the following files would be
REM           overwritten by merge
REM
REM  ผู้ใช้จึงยังรันโค้ดเก่าอยู่โดยไม่รู้ตัว ซึ่งเกิดขึ้นมาแล้วสองครั้ง
REM  ครั้งหนึ่งกับ db\ysc.sqlite และอีกครั้งกับ data\processed\ml_benchmark.json
REM
REM  ไฟล์นี้ commit ผลที่รันไว้ก่อน แล้วค่อย pull จึงไม่มีอะไรหาย
REM
REM  วิธีใช้ (รันจากโฟลเดอร์ repo)
REM    scripts\sync.bat
REM ===========================================================================

setlocal
cd /d "%~dp0.."

echo ======================================================================
echo  ดึงโค้ดใหม่จาก GitHub
echo ======================================================================
echo.

echo [1/3] เก็บไฟล์ผลที่รันไว้ก่อน
git add -f db/ysc.sqlite 2>nul
if exist "data\processed" git add data/processed
if exist "figures" git add figures

git diff --cached --quiet
if errorlevel 1 (
    git commit -q -m "ข้อมูล: ผลที่รันไว้ก่อน sync"
    echo        บันทึกผลที่ค้างไว้แล้ว
) else (
    echo        ไม่มีผลค้าง ข้ามไป
)

echo.
echo [2/3] ดึงโค้ดใหม่
git pull --no-rebase
if errorlevel 1 (
    echo.
    echo [หยุด] ดึงไม่สำเร็จ
    echo        ถ้าขึ้นว่า CONFLICT ให้ส่งข้อความทั้งหมดมาถามก่อน
    echo        อย่าเพิ่งแก้เอง เพราะไฟล์ฐานข้อมูลแก้ conflict มือไม่ได้
    goto :end
)

echo.
echo [3/3] ตรวจว่าโค้ดยังทำงานได้
call python -m src.cli doctor
if errorlevel 1 (
    echo.
    echo [เตือน] doctor ไม่ผ่าน — ดูข้อความด้านบน
    goto :end
)

echo.
echo ======================================================================
echo  เรียบร้อย ได้โค้ดใหม่แล้ว
echo ======================================================================

:end
endlocal
pause
