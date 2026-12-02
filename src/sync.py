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
    4. push ผลขึ้น GitHub ถ้าเครื่องนี้มีคอมมิตมากกว่า
       ถ้าไม่ทำ ผลที่คอมมิตในขั้นที่ 1 จะค้างอยู่เครื่องเดียว
       และสาขาจะห่างจาก origin ขึ้นทุกรอบจนชน conflict ซ้ำ ๆ
    5. ตรวจด้วย doctor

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


def unquote_git_path(path: str) -> str:
    """
    ถอดรหัสชื่อไฟล์ที่ git หนีอักขระให้

    🔴 git ครอบชื่อที่มีอักขระนอก ASCII ด้วยเครื่องหมายคำพูด แล้วหนีเป็นเลขฐานแปด
    ------------------------------------------------------------------
    เคสจริง 1 ธ.ค. 2569: conflict ที่ figures/คำอธิบายรูป.md
    git diff --name-only คืนค่ามาเป็น

        "figures/\\340\\270\\204\\340\\270\\263..."

    ชื่อจึงไม่ขึ้นต้นด้วย figures/ ทำให้ถูกจัดเป็นซอร์สโค้ด แล้วหยุดทั้งหมด
    ทั้งที่เป็นไฟล์ผลที่แก้ conflict ให้เองได้ ผู้ใช้จึงติดค้างกลาง merge

    เลขฐานแปดที่ได้คือไบต์ของ UTF-8 จึงต้องรวมไบต์แล้วค่อยถอดเป็นข้อความ
    """
    s = str(path).strip()
    if not (len(s) >= 2 and s.startswith('"') and s.endswith('"')):
        return s

    body = s[1:-1]
    out = bytearray()
    i = 0
    simple = {"a": 7, "b": 8, "f": 12, "n": 10, "r": 13, "t": 9, "v": 11,
              "\\": 92, '"': 34}
    while i < len(body):
        ch = body[i]
        if ch != "\\":
            out.extend(ch.encode("utf-8"))
            i += 1
            continue
        nxt = body[i + 1] if i + 1 < len(body) else ""
        if nxt in simple:
            out.append(simple[nxt])
            i += 2
        elif len(body) >= i + 4 and all(c in "01234567" for c in body[i + 1:i + 4]):
            out.append(int(body[i + 1:i + 4], 8))
            i += 4
        else:                                      # pragma: no cover - รูปแบบแปลก
            out.extend(nxt.encode("utf-8"))
            i += 2
    return out.decode("utf-8", errors="replace")


def is_generated(path: str) -> bool:
    """ไฟล์นี้เป็นผลลัพธ์ที่สร้างใหม่ได้หรือไม่"""
    p = unquote_git_path(path).replace("\\", "/").lstrip("./")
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
    """
    เรียก git โดยสั่งไม่ให้หนีอักขระในชื่อไฟล์

    core.quotepath=false ทำให้ git คืนชื่อไฟล์ภาษาไทยมาตรง ๆ แทนที่จะเป็น
    เลขฐานแปดครอบเครื่องหมายคำพูด เป็นการกันปัญหาตั้งแต่ต้นทาง
    ส่วน unquote_git_path ยังเก็บไว้เป็นตาข่ายรอง เผื่อ git รุ่นเก่า
    หรือการตั้งค่าของเครื่องที่ไม่รับค่านี้
    """
    return subprocess.run(["git", "-c", "core.quotepath=false", *args],
                          capture_output=True, text=True,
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


def ahead_count(remote: str, branch: str) -> int:
    """จำนวนคอมมิตที่เครื่องนี้มีมากกว่า GitHub"""
    out = _git("rev-list", "--count",
               "{}/{}..HEAD".format(remote, branch)).stdout
    try:
        return int(out.strip() or 0)
    except ValueError:                             # pragma: no cover - git แปลก
        return 0


def push_results(remote: str, branch: str) -> tuple[str, int]:
    """
    ส่งคอมมิตที่ค้างอยู่ขึ้น GitHub คืน (สถานะ, จำนวนคอมมิต)

    🔴 ทำไม sync ต้อง push ไม่ใช่ดึงลงมาฝ่ายเดียว
    ------------------------------------------------------------------
    เคสจริง 2 ธ.ค. 2569: scaffold-baseline วัดผลต่างการคงแกนได้ 18.0 จุด
    เป็นตัวเลขที่พิสูจน์ข้ออ้างในชื่อโครงงาน sync คอมมิตไฟล์ผลให้ในขั้นที่ 1
    แล้วดึงโค้ดใหม่ลงมา แต่ไม่เคย push ผลคือไฟล์นั้นไม่เคยขึ้น GitHub

    และผลข้างเคียงที่หนักกว่า คือสาขาของเครื่องผู้ใช้ห่างจาก origin
    ขึ้นเรื่อย ๆ ทุกครั้งที่รัน sync จนไฟล์ผลชน conflict ซ้ำทุกรอบ
    การ push ปิดวงจรนี้ สองเครื่องจึงกลับมาอยู่จุดเดียวกันทุกครั้ง
    """
    n = ahead_count(remote, branch)
    if n == 0:
        return ("nothing", 0)
    rc = _git("push", remote, "HEAD:{}".format(branch)).returncode
    return ("ok" if rc == 0 else "failed", n)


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

    _say("\n[1/4] เก็บไฟล์ผลที่รันไว้ก่อน")
    _say("      บันทึกผลที่ค้างไว้แล้ว" if stage_results()
         else "      ไม่มีผลค้าง ข้ามไป")

    _say("\n[2/4] ดึงโค้ดใหม่")
    pull = _git("pull", "--no-rebase", "--no-edit", args.remote, args.branch)
    said_by_git = (pull.stdout.rstrip() or pull.stderr.rstrip())
    if pull.returncode == 0:
        _say(said_by_git)

    if pull.returncode != 0:
        paths = conflicted_paths()
        if not paths:
            _say(said_by_git)
            _say("\n[หยุด] ดึงไม่สำเร็จ และไม่ใช่เพราะ conflict")
            _say("       ส่งข้อความทั้งหมดนี้มาถาม")
            return 1

        auto, stop = classify_conflicts(paths)
        if stop:
            # 🔴 พอถึงเวลาที่ต้องให้คนตัดสินใจ การซ่อนข้อมูลคือการทำให้ตัดสินใจผิด
            _say(said_by_git)
            _say("\n[หยุด] มี conflict ที่ไม่ใช่ไฟล์ผล ต้องให้คนดูก่อน")
            for p in stop:
                _say("       {}".format(unquote_git_path(p)))
            _say("\n       ยกเลิกการรวมด้วย:  git merge --abort")
            _say("       แล้วส่งข้อความทั้งหมดนี้มาถาม อย่าเพิ่งแก้เอง")
            return 1

        # 🔴 คำว่า CONFLICT ควรแปลว่า "หยุด มาดูหน่อย"
        # ถ้ามันขึ้นเต็มจอทุกครั้งที่ทุกอย่างปกติ ความหมายนั้นจะหายไป
        # แล้ววันที่ conflict จริงโผล่มา จะไม่มีใครทันเห็น
        _say("      ไฟล์ผล {} ไฟล์ต่างกัน เอาฝั่งที่ดึงมาจาก GitHub"
             .format(len(auto)))
        for p in auto:
            real = unquote_git_path(p)
            _git("checkout", "--theirs", "--", real)
            _git("add", "--", real)
            _say("       {}".format(real))
        if _git("commit", "-q", "--no-edit").returncode != 0:
            _say("\n[หยุด] ปิดการรวมไม่สำเร็จ ส่งข้อความทั้งหมดมาถาม")
            return 1
        _say("       รวมเรียบร้อย ไฟล์ผลจะถูกเขียนทับเมื่อรันคำสั่งครั้งถัดไป")

    _say("\n[3/4] ส่งผลขึ้น GitHub")
    status, n = push_results(args.remote, args.branch)
    if status == "nothing":
        _say("      ไม่มีผลใหม่ให้ส่ง ตรงกับ GitHub อยู่แล้ว")
    elif status == "ok":
        _say("      ส่งขึ้นแล้ว {} คอมมิต ผลมีสำเนาบน GitHub".format(n))
    else:
        _say("      [เตือน] ส่งไม่สำเร็จ {} คอมมิตยังค้างอยู่เครื่องนี้".format(n))
        _say("      ผลไม่ได้หายไปไหน เช็กเน็ตแล้วรัน scripts\\sync.bat ใหม่")

    if args.skip_doctor:
        _say("\n" + "=" * 70)
        _say(" เรียบร้อย ได้โค้ดใหม่แล้ว")
        _say("=" * 70)
        return 0

    _say("\n[4/4] ตรวจว่าโค้ดยังทำงานได้")
    doctor = subprocess.run([sys.executable, "-m", "src.cli", "doctor"])

    _say("\n" + "=" * 70)
    if doctor.returncode != 0:
        _say(" ได้โค้ดใหม่แล้ว แต่ doctor ไม่ผ่าน — ดูข้อความด้านบน")
    elif status == "failed":
        _say(" ได้โค้ดใหม่แล้ว แต่ยังส่งผลขึ้น GitHub ไม่ได้")
    else:
        _say(" เรียบร้อย สองเครื่องตรงกันแล้ว")
    _say("=" * 70)
    return doctor.returncode


if __name__ == "__main__":                                 # pragma: no cover
    sys.exit(main())
