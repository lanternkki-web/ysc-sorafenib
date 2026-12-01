@echo off
chcp 65001 >nul
REM ===========================================================================
REM  sync.bat — ตัวเรียกฝั่ง Windows ของ python -m src.cli sync
REM
REM  🔴 ห้ามใส่ตรรกะลงในไฟล์นี้
REM  --------------------------------------------------------------------
REM  เวอร์ชันแรกเขียนตรรกะไว้ใน batch ทั้งหมด แล้วพังบนเครื่องจริง
REM  1 ธ.ค. 2569 ด้วยข้อความ
REM
REM    '-no-edit' is not recognized as an internal or external command
REM    : was unexpected at this time.
REM    เจอ conflict กำลังดูว่าอยู่ที่ไฟล์ไหน      <- ขึ้นทั้งที่ merge สำเร็จ
REM
REM  cmd.exe ที่ตั้ง chcp 65001 พร้อมข้อความไทย ไปป์ และ for /f ซ้อน if
REM  ทำให้ตัวแปลคำสั่งอ่านผิด และ batch เขียนเทสต์ไม่ได้
REM  ความผิดพลาดจึงไปโผล่บนเครื่องผู้ใช้เสมอ
REM
REM  ตรรกะทั้งหมดอยู่ใน src/sync.py ซึ่งมีเทสต์คุม
REM ===========================================================================

cd /d "%~dp0.."
python -m src.cli sync %*
pause
