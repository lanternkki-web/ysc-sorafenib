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
git pull --no-rebase --no-edit
if errorlevel 1 goto :conflict
goto :check

:conflict
REM  conflict ที่ไฟล์ผลซึ่งคำสั่งเขียนทับใหม่ทุกครั้ง ให้แก้เองโดยเอาฝั่งที่ดึงมา
REM  ผู้ใช้รันคำสั่งทีก็ได้ไฟล์ของตัวเองกลับมาอยู่แล้ว การให้มานั่งแก้ด้วยมือ
REM  จึงไม่มีประโยชน์ และไม่มีทางรู้ว่าต้องเลือกฝั่งไหน
REM
REM  แต่ conflict ที่ซอร์สโค้ดเป็นคนละเรื่อง ต้องหยุดให้คนดูเสมอ
echo.
echo        เจอ conflict กำลังดูว่าอยู่ที่ไฟล์ไหน

set "OTHER="
for /f "delims=" %%F in ('git diff --name-only --diff-filter=U') do (
    echo %%F | findstr /b /c:"data/processed/" /c:"figures/" /c:"db/" >nul
    if errorlevel 1 (
        set "OTHER=1"
        echo        ไม่ใช่ไฟล์ผล: %%F
    ) else (
        git checkout --theirs -- "%%F"
        git add -- "%%F"
        echo        แก้ให้แล้ว (ไฟล์ผล): %%F
    )
)

if defined OTHER (
    echo.
    echo [หยุด] มี conflict ที่ไม่ใช่ไฟล์ผล ต้องให้คนดูก่อน
    echo        ยกเลิกการรวมด้วย  git merge --abort
    echo        แล้วส่งข้อความทั้งหมดนี้มาถาม อย่าเพิ่งแก้เอง
    goto :end
)

git commit -q --no-edit
if errorlevel 1 (
    echo.
    echo [หยุด] ปิดการรวมไม่สำเร็จ ส่งข้อความทั้งหมดมาถาม
    goto :end
)
echo        รวมเรียบร้อย ไฟล์ผลจะถูกเขียนทับเมื่อรันคำสั่งครั้งถัดไป

:check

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
