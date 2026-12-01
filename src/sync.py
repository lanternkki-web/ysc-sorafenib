# -*- coding: utf-8 -*-
"""
sync.py — ดึงโค้ดใหม่จาก GitHub โดยไม่ติดไฟล์ผลที่เพิ่งรัน

ปัญหาที่ไฟล์นี้แก้
---------------------------------------------------------------------------
ไฟล์ผล (db, data/processed, figures) ถูกเก็บใน git โดยตั้งใจ เพื่อให้
ผลการทดลองมีสำเนาบน GitHub แต่ผลข้างเคียงคือทุกครั้งที่รันคำสั่งใด ๆ
ไฟล์เหล่านี้ถูกเขียนทับ working tree จึงสกปรกเสมอ แล้ว git pull ถูกยกเลิก

    error: Your local changes to the following files would be
           overwritten by merge: data/processed/ml_benchmark.json
    Aborting

อันตรายเพราะ pull ถูกยกเลิกแต่คำสั่งถัดไปยังรันได้ตามปกติ ผู้ใช้จึงรันโค้ดเก่า
ต่อโดยไม่รู้ตัว แล้วรายงานผลจากโค้ดเวอร์ชันเก่า ไม่มีอะไรฟ้องเลย

ลำดับที่ใช้
    1. commit ไฟล์ผลที่ค้างไว้ก่อน (ไม่ใช่ลบหรือ stash จึงไม่มีอะไรหาย)
    2. git pull
    3. ถ้า conflict อยู่แค่ในไฟล์ผล แก้ให้เองโดยเอาฝั่งที่ดึงมา
       ถ้ามีไฟล์โค้ดปนมาแม้ไฟล์เดียว หยุดทั้งหมด ให้คนดู
    4. ตรวจด้วย doctor

🔴 ทำไมเป็น Python ไม่ใช่ batch
---------------------------------------------------------------------------
เวอร์ชันแรกเขียนเป็น batch ล้วน แล้วพังบนเครื่องจริง 1 ธ.ค. 2569

    '-no-edit' is not recognized as an internal or external command
    : was unexpected at this time.
    เจอ conflict กำลังดูว่าอยู่ที่ไฟล์ไหน      <- ขึ้นทั้งที่ merge สำเร็จ

cmd.exe ที่ตั้ง chcp 65001 พร้อมข้อความไทย ไปป์ และ for /f ซ้อน if
ทำให้ตัวแปลคำสั่งอ่านผิด บล็อกจัดการ conflict จึงทำงานทั้งที่ไม่มี conflict

และ batch เขียนเทสต์ไม่ได้ ความผิดพลาดจึงไปโผล่บนเครื่องผู้ใช้เสมอ

ใช้งาน
---------------------------------------------------------------------------
    python -m src.cli sync
    scripts\\sync.bat          (บน Windows เรียกตัวเดียวกัน)
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from typing import Sequence

# โฟลเดอร์ที่เก็บผลลัพธ์ซึ่งคำสั่งเขียนทับใหม่ทุกครั้งที่รัน
# conflict ในนี้แก้ให้เองได้ เพราะผู้ใช้รันคำสั่งทีก็ได้ไฟล์ของตัวเองกลับมา
GENERATED_PREFIXES = ("data/processed/", "figures/", "db/")


def is_generated(path: str) -> bool:
    """ไฟล์นี้เป็นผลลัพธ์ที่สร้างใหม่ได้หรือไม่"""
    p = str(path).replace("\\", "/").lstrip("./")
    return any(p.startswith(prefix) for prefix in GENERATED_PREFIXES)


def classify_conflicts(paths: Sequence[str]) -> tuple[list[str], list[str]]:
    """
    แยกไฟล์ที่ conflict เป็น (แก้ให้เองได้, ต้องให้คนดู)

    🔴 ถ้ามีไฟล์โค้ดปนมาแม้ไฟล์เดียว ต้องไม่แก้อะไรเลย
    ห้ามแก้ไฟล์ผลให้เองแล้วปล่อยไฟล์โค้ดค้างไว้ครึ่ง ๆ กลาง ๆ
    เพราะผู้ใช้จะเหลือ repo ที่อยู่ระหว่าง merge โดยไม่รู้ว่าต้องทำอะไรต่อ
    """
    stop = [p for p in paths if not is_generated(p)]
    if stop:
        return [], stop
    return list(paths), []


# ===========================================================================
# การเรียก git
# ===========================================================================

def _git(*args: str, check: bool = False) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], capture_output=True, text=True,
                          encoding="utf-8", errors="replace", check=check)


def _say(line: str = "") -> None:
    print(line, flush=True)


def stage_results() -> bool:
    """เก็บไฟล์ผลที่ค้างไว้เป็นคอมมิต คืน True ถ้ามีอะไรให้เก็บ"""
    _git("add", "-f", "db/ysc.sqlite")
    for folder in ("data/processed", "figures"):
        if Path(folder).is_dir():
            _git("add", folder)

    if _git("diff", "--cached", "--quiet").returncode == 0:
        return False
    _git("commit", "-q", "-m", "ข้อมูล: ผลที่รันไว้ก่อน sync", check=True)
    return True


def conflicted_paths() -> list[str]:
    out = _git("diff", "--name-only", "--diff-filter=U").stdout
    return [ln.strip() for ln in out.splitlines() if ln.strip()]


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="ดึงโค้ดใหม่จาก GitHub โดยไม่ติดไฟล์ผลที่เพิ่งรัน")
    ap.add_argument("--remote", default="origin")
    ap.add_argument("--branch", default="main")
    ap.add_argument("--skip-doctor", action="store_true")
    args = ap.parse_args(argv)

    _say("=" * 70)
    _say(" ดึงโค้ดใหม่จาก GitHub")
    _say("=" * 70)

    _say("\n[1/3] เก็บไฟล์ผลที่รันไว้ก่อน")
    _say("      บันทึกผลที่ค้างไว้แล้ว" if stage_results()
         else "      ไม่มีผลค้าง ข้ามไป")

    _say("\n[2/3] ดึงโค้ดใหม่")
    pull = _git("pull", "--no-rebase", "--no-edit", args.remote, args.branch)
    _say(pull.stdout.rstrip() or pull.stderr.rstrip())

    if pull.returncode != 0:
        paths = conflicted_paths()
        if not paths:
            _say("\n[หยุด] ดึงไม่สำเร็จ และไม่ใช่เพราะ conflict")
            _say("       ส่งข้อความทั้งหมดนี้มาถาม")
            return 1

        auto, stop = classify_conflicts(paths)
        if stop:
            _say("\n[หยุด] มี conflict ที่ไม่ใช่ไฟล์ผล ต้องให้คนดูก่อน")
            for p in stop:
                _say("       {}".format(p))
            _say("\n       ยกเลิกการรวมด้วย:  git merge --abort")
            _say("       แล้วส่งข้อความทั้งหมดนี้มาถาม อย่าเพิ่งแก้เอง")
            return 1

        _say("\n       conflict อยู่แค่ในไฟล์ผล แก้ให้เองโดยเอาฝั่งที่ดึงมา")
        for p in auto:
            _git("checkout", "--theirs", "--", p)
            _git("add", "--", p)
            _say("       {}".format(p))
        if _git("commit", "-q", "--no-edit").returncode != 0:
            _say("\n[หยุด] ปิดการรวมไม่สำเร็จ ส่งข้อความทั้งหมดมาถาม")
            return 1
        _say("       รวมเรียบร้อย ไฟล์ผลจะถูกเขียนทับเมื่อรันคำสั่งครั้งถัดไป")

    if args.skip_doctor:
        _say("\n" + "=" * 70)
        _say(" เรียบร้อย ได้โค้ดใหม่แล้ว")
        _say("=" * 70)
        return 0

    _say("\n[3/3] ตรวจว่าโค้ดยังทำงานได้")
    doctor = subprocess.run([sys.executable, "-m", "src.cli", "doctor"])

    _say("\n" + "=" * 70)
    if doctor.returncode == 0:
        _say(" เรียบร้อย ได้โค้ดใหม่แล้ว")
    else:
        _say(" ได้โค้ดใหม่แล้ว แต่ doctor ไม่ผ่าน — ดูข้อความด้านบน")
    _say("=" * 70)
    return doctor.returncode


if __name__ == "__main__":                                 # pragma: no cover
    sys.exit(main())
