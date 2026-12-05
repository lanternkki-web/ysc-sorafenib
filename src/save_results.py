# -*- coding: utf-8 -*-
"""
save_results.py — บันทึกผลการทดลองขึ้น GitHub

ปัญหาที่ไฟล์นี้แก้
---------------------------------------------------------------------------
🔴 เคสจริง 5 ธ.ค. 2569 — ผล docking 810 งานค้างอยู่เครื่องเดียวโดยไม่รู้ตัว

เวอร์ชัน batch ทำสี่ขั้นแบบนี้ ตรวจ -> add -> commit -> push
รอบแรก push ถูกปฏิเสธเพราะ GitHub มีคอมมิตที่เครื่องนี้ยังไม่มี

    ! [rejected]  main -> main (fetch first)
    [หยุด] push ไม่สำเร็จ เช็กการเชื่อมต่อเน็ตแล้วลองใหม่

คำแนะนำนั้นผิดสาเหตุด้วย ไม่ได้เกี่ยวกับอินเทอร์เน็ตเลย

ผู้ใช้รันซ้ำ คราวนี้ไม่มีอะไรใหม่ให้คอมมิตแล้ว สคริปต์จึงขึ้นว่า

    ไม่มีอะไรเปลี่ยนแปลงตั้งแต่ครั้งที่แล้ว ไม่ต้องบันทึกซ้ำ

แล้วจบทันทีโดยไม่ลอง push อีกเลย ข้อความอ่านเหมือนทุกอย่างเรียบร้อย
ทั้งที่คอมมิตจากรอบแรกยังค้างอยู่ และ GitHub ยังมีผลเก่าอยู่ 437 งาน

บทเรียน: "ไม่มีอะไรใหม่ให้คอมมิต" ไม่ได้แปลว่า "ไม่มีอะไรให้ส่ง"

ลำดับที่ใช้
    1. ตรวจว่าโค้ดยังทำงานได้ (ข้ามได้ด้วย --skip-tests)
    2. เก็บไฟล์ผลเป็นคอมมิต ถ้ามีอะไรเปลี่ยน
    3. ดึงของใหม่จาก GitHub ก่อนเสมอ เพราะอีกเครื่องอาจส่งขึ้นไปแล้ว
    4. ส่งขึ้นถ้ายังมีคอมมิตค้าง ไม่ว่าขั้นที่ 2 จะสร้างคอมมิตใหม่หรือไม่

ใช้งาน
---------------------------------------------------------------------------
    python -m src.cli save-results "ข้อความอธิบาย"
    scripts\\save-results.bat "ข้อความอธิบาย"
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from typing import Mapping, Sequence

from .sync import _git, _say


def ahead_count(remote: str, branch: str) -> int:
    """
    จำนวนคอมมิตที่เครื่องนี้มีมากกว่า GitHub

    🔴 มีสำเนาของตัวเองแทนที่จะยืมจาก sync
    เพราะต้องใช้ _git ตัวเดียวกับไฟล์นี้ ไม่งั้นเวลาเขียนเทสต์แทนที่ _git
    ฟังก์ชันนี้จะยังเรียก git ของจริงอยู่ แล้วเทสต์จะผ่าน/ไม่ผ่านแบบสุ่ม
    ตามสถานะ repo ของเครื่องที่รันเทสต์
    """
    out = _git("rev-list", "--count",
               "{}/{}..HEAD".format(remote, branch)).stdout
    try:
        return int(out.strip() or 0)
    except ValueError:                             # pragma: no cover
        return 0

#: ไฟล์ผลที่ต้องเก็บขึ้น GitHub เสมอ
#: 🔴 db ถูกกันไว้ใน .gitignore จึงต้อง -f การต้องพิมพ์ -f ทำให้การบันทึกผล
#: เป็นการจงใจเสมอ ไม่ใช่เผลอ
FORCED = ("db/ysc.sqlite",)
FOLDERS = ("data/processed", "figures", "docs")
FILES = ("VERSION", "README.md")


def shrinking_receptors(local: Mapping[str, int],
                        remote: Mapping[str, int]) -> list[tuple[str, int, int]]:
    """
    receptor ที่เครื่องนี้มีคะแนนน้อยกว่าบน GitHub

    🔴 เคสจริง 5 ธ.ค. 2569 — เกือบทับผล docking 373 งานของอีกเครื่อง
    ------------------------------------------------------------------
    ฐานข้อมูลในเครื่องหนึ่งมีคะแนน B-RAF 437 งาน ส่วนบน GitHub มี 810
    เพราะอีกเครื่องรันต่อแล้วส่งขึ้นไปก่อน ถ้าเครื่องแรกคอมมิตทับไป
    ผลที่คำนวณไปแล้วราว 12 CPU-hours จะหายโดยไม่มีอะไรฟ้องเลย
    เพราะ git มองว่าไฟล์ .sqlite เป็นก้อนไบนารีก้อนเดียว ไม่ใช่ตาราง

    จำนวนคะแนนมีแต่เพิ่มขึ้น ไม่มีวันลดลงเอง การที่น้อยลงจึงแปลว่า
    กำลังจะทับของใหม่ด้วยของเก่าเสมอ
    """
    out = []
    for name, n_remote in sorted(remote.items()):
        n_local = int(local.get(name, 0))
        if name in local and n_local < int(n_remote):
            out.append((name, n_local, int(n_remote)))
    return out


def score_counts(path) -> dict[str, int]:
    """จำนวนคะแนนของแต่ละ receptor ในไฟล์ฐานข้อมูลหนึ่งไฟล์"""
    from .peek_db import peek

    return {name: done for name, _jobs, done in peek(path).receptors}


def remote_score_counts(remote: str, branch: str, db_path: str):
    """
    จำนวนคะแนนของไฟล์ฐานข้อมูลที่อยู่บน GitHub ตอนนี้

    คืน None ถ้าอ่านไม่ได้ เช่นยังไม่เคยส่งขึ้นไป หรือไม่มีเน็ต
    กรณีนั้นข้ามการตรวจไป ไม่ใช่หยุดการบันทึกผล
    """
    import tempfile

    _git("fetch", "-q", remote, branch)
    res = subprocess.run(
        ["git", "show", "{}/{}:{}".format(remote, branch, db_path)],
        capture_output=True)
    if res.returncode != 0 or not res.stdout:
        return None
    with tempfile.NamedTemporaryFile(suffix=".sqlite", delete=False) as fh:
        fh.write(res.stdout)
        tmp = fh.name
    try:
        return score_counts(tmp)
    except Exception:                              # pragma: no cover - ไฟล์แปลก
        return None
    finally:
        Path(tmp).unlink(missing_ok=True)


def run_tests() -> bool:
    """รันเทสต์ทั้งชุด คืน True ถ้าผ่าน"""
    return subprocess.run([sys.executable, "-m", "pytest", "-q"]).returncode == 0


def stage_everything() -> bool:
    """เก็บไฟล์ผลทั้งหมดเข้า index คืน True ถ้ามีอะไรให้คอมมิต"""
    for path in FORCED:
        if Path(path).exists():
            _git("add", "-f", path)
    for folder in FOLDERS:
        if Path(folder).is_dir():
            _git("add", folder)
    for f in FILES:
        if Path(f).exists():
            _git("add", f)
    return _git("diff", "--cached", "--quiet").returncode != 0


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m src.cli save-results",
        description="บันทึกผลการทดลองขึ้น GitHub")
    ap.add_argument("message", nargs="?", default="บันทึกผลการทดลอง")
    ap.add_argument("--remote", default="origin")
    ap.add_argument("--branch", default="main")
    ap.add_argument("--skip-tests", action="store_true",
                    help="ข้ามการรันเทสต์ ใช้เมื่อเพิ่งรันไปแล้ว")
    ap.add_argument("--allow-shrink", action="store_true",
                    help="ยอมให้บันทึกแม้คะแนนน้อยกว่าบน GitHub "
                         "ใช้เมื่อจงใจย้อนผลกลับเท่านั้น")
    args = ap.parse_args(list(argv) if argv is not None else None)

    _say("=" * 70)
    _say(" บันทึกผลการทดลองขึ้น GitHub")
    _say("=" * 70)

    if not args.skip_tests:
        _say("\n[1/4] ตรวจว่าโค้ดยังทำงานได้")
        if not run_tests():
            _say("\n[หยุด] มีเทสต์ไม่ผ่าน ไม่ควรบันทึกผลตอนที่โค้ดยังมีปัญหา")
            return 1

    # 🔴 ตรวจก่อนว่ากำลังจะทับผลที่อีกเครื่องส่งขึ้นไปแล้วหรือเปล่า
    if not args.allow_shrink:
        remote = remote_score_counts(args.remote, args.branch, FORCED[0])
        if remote is not None and Path(FORCED[0]).exists():
            shrink = shrinking_receptors(score_counts(FORCED[0]), remote)
            if shrink:
                _say("\n" + "=" * 70)
                _say(" 🔴 หยุด — กำลังจะทับผลที่อยู่บน GitHub ด้วยของที่เก่ากว่า")
                _say("=" * 70)
                for name, mine, theirs in shrink:
                    _say("      {:<16}เครื่องนี้ {:,}  บน GitHub {:,}"
                         .format(name, mine, theirs))
                _say("")
                _say("      จำนวนคะแนนมีแต่เพิ่มขึ้น ไม่มีวันลดลงเอง")
                _say("      แปลว่าอีกเครื่องรันต่อแล้วส่งขึ้นไปก่อน")
                _say("")
                _say("      ดึงของใหม่มาก่อนด้วย:  scripts\\sync.bat")
                _say("      แล้วค่อยบันทึกผลใหม่อีกครั้ง")
                return 1

    _say("\n[2/4] เก็บไฟล์ผลการทดลอง")
    if stage_everything():
        _git("commit", "-q", "-m", "ข้อมูล: {}".format(args.message))
        _say("      บันทึกเป็นคอมมิตแล้ว")
    else:
        # 🔴 ไม่ได้แปลว่าไม่มีอะไรให้ส่ง คอมมิตจากรอบก่อนอาจยังค้างอยู่
        _say("      ไม่มีไฟล์ผลที่เปลี่ยนไป")

    _say("\n[3/4] ดึงของใหม่จาก GitHub ก่อน")
    pull = _git("pull", "--no-rebase", "--no-edit", args.remote, args.branch)
    _say(pull.stdout.rstrip() or pull.stderr.rstrip())
    if pull.returncode != 0:
        _say("\n[หยุด] ดึงไม่สำเร็จ — ส่งข้อความทั้งหมดนี้มาถาม")
        _say("       ผลที่บันทึกไว้ยังอยู่ ไม่ได้หายไปไหน")
        return 1

    _say("\n[4/4] ส่งขึ้น GitHub")
    n = ahead_count(args.remote, args.branch)
    if n == 0:
        _say("      ไม่มีคอมมิตค้าง ตรงกับ GitHub อยู่แล้ว")
        _say("\n" + "=" * 70)
        _say(" เรียบร้อย ผลการทดลองมีสำเนาบน GitHub แล้ว")
        _say("=" * 70)
        return 0

    _say("      มีคอมมิตค้างอยู่ {} คอมมิต".format(n))
    if _git("push", args.remote, "HEAD:{}".format(args.branch)).returncode != 0:
        _say("\n" + "=" * 70)
        _say(" 🔴 ผลการทดลองยังไม่ได้ขึ้น GitHub")
        _say("=" * 70)
        _say("      ส่งไม่สำเร็จ คอมมิต {} คอมมิตยังอยู่ในเครื่องนี้".format(n))
        _say("      งานไม่ได้หายไปไหน แต่ยังไม่มีสำเนาที่อื่น")
        _say("      ลองรันคำสั่งนี้ใหม่อีกครั้ง ถ้ายังไม่ได้ให้ส่งข้อความมาถาม")
        return 1

    _say("      ส่งขึ้นแล้ว {} คอมมิต".format(n))
    _say("\n" + "=" * 70)
    _say(" เรียบร้อย ผลการทดลองมีสำเนาบน GitHub แล้ว")
    _say("=" * 70)
    return 0


if __name__ == "__main__":                                 # pragma: no cover
    sys.exit(main())
