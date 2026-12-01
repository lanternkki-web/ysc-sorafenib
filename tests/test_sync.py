# -*- coding: utf-8 -*-
"""
ชุดทดสอบ src/sync.py — ดึงโค้ดใหม่โดยไม่ติดไฟล์ผลที่เพิ่งรัน

ทำไมย้ายจาก .bat มาเป็น Python
---------------------------------------------------------------------------
เวอร์ชันแรกเขียนเป็น batch ล้วน แล้วพังบนเครื่องจริง 1 ธ.ค. 2569

    '-no-edit' is not recognized as an internal or external command
    : was unexpected at this time.
    เจอ conflict กำลังดูว่าอยู่ที่ไฟล์ไหน      <- ขึ้นทั้งที่ merge สำเร็จ

cmd.exe ที่ตั้ง chcp 65001 พร้อมข้อความไทย ไปป์ และ for /f ซ้อน if
ทำให้ตัวแปลคำสั่งอ่านผิด บล็อกจัดการ conflict จึงทำงานทั้งที่ไม่มี conflict

และ batch เขียนเทสต์ไม่ได้เลย ความผิดพลาดจึงไปโผล่บนเครื่องผู้ใช้เสมอ
ตรรกะทั้งหมดจึงย้ายมาอยู่ใน Python ซึ่งโครงงานนี้ต้องมีอยู่แล้ว
ส่วนไฟล์ .bat เหลือหน้าที่เดียวคือเรียก python
"""

from __future__ import annotations

import pytest

from src.sync import GENERATED_PREFIXES, classify_conflicts, is_generated


# ===========================================================================
# 1. แยกไฟล์ผล ออกจากซอร์สโค้ด
# ===========================================================================

@pytest.mark.parametrize("path", [
    "data/processed/ml_benchmark.json",
    "data/processed/chembl/RAF1_ic50.csv",
    "figures/fig_pareto.png",
    "figures/คำอธิบายรูป.md",
    "db/ysc.sqlite",
])
def test_generated_outputs_are_recognised(path):
    """ไฟล์ผลที่คำสั่งเขียนทับใหม่ทุกครั้ง"""
    assert is_generated(path)


@pytest.mark.parametrize("path", [
    "src/rank_results.py",
    "config/config.yaml",
    "tests/test_rank_results.py",
    "README.md",
    "scripts/sync.bat",
    "receptors/craf_model.pdbqt",
])
def test_source_files_are_not_treated_as_generated(path):
    """
    🔴 ซอร์สโค้ดต้องไม่ถูกแก้ conflict ให้อัตโนมัติเด็ดขาด

    การเลือกฝั่งให้เองในไฟล์โค้ดคือการทิ้งงานของใครคนหนึ่งโดยไม่มีใครเห็น
    """
    assert not is_generated(path)


def test_a_path_that_merely_contains_a_generated_folder_name_is_not_generated():
    """ต้องเทียบจากต้นทาง ไม่ใช่หาคำที่ไหนก็ได้ในเส้นทาง"""
    assert not is_generated("src/data/processed/helper.py")
    assert not is_generated("tests/figures/test_helper.py")


def test_windows_backslash_paths_are_handled():
    """git คืนเส้นทางด้วย / เสมอ แต่กันไว้เผื่อมีใครส่งแบบ Windows มา"""
    assert is_generated("data\\processed\\ranking.csv")
    assert is_generated("figures\\fig_mmp.svg")


# ===========================================================================
# 2. ตัดสินใจว่าจะแก้เองหรือหยุด
# ===========================================================================

def test_conflicts_only_in_generated_files_can_be_resolved():
    auto, stop = classify_conflicts([
        "data/processed/ml_benchmark.json",
        "figures/fig_pareto.png",
    ])
    assert auto == ["data/processed/ml_benchmark.json", "figures/fig_pareto.png"]
    assert stop == []


def test_any_source_conflict_stops_everything():
    """
    🔴 มีไฟล์โค้ดปนมาแม้ไฟล์เดียว ต้องหยุดทั้งหมด

    ห้ามแก้ไฟล์ผลให้เองแล้วปล่อยไฟล์โค้ดค้างไว้ครึ่ง ๆ กลาง ๆ
    เพราะผู้ใช้จะเหลือ repo ที่อยู่ระหว่าง merge โดยไม่รู้ว่าต้องทำอะไรต่อ
    """
    auto, stop = classify_conflicts([
        "data/processed/ranking.csv",
        "src/rank_results.py",
    ])
    assert stop == ["src/rank_results.py"]
    assert auto == [], "ถ้าต้องหยุด ห้ามแก้อะไรเลย"


def test_no_conflicts_means_nothing_to_do():
    assert classify_conflicts([]) == ([], [])


def test_generated_prefixes_are_the_three_output_folders():
    """รายการนี้ต้องตรงกับโฟลเดอร์ผลลัพธ์จริงของโครงงาน"""
    assert set(GENERATED_PREFIXES) == {"data/processed/", "figures/", "db/"}


# ===========================================================================
# 3. ตัวเรียกฝั่ง Windows
# ===========================================================================

def test_bat_file_only_calls_python():
    """
    ไฟล์ .bat ต้องไม่มีตรรกะเหลืออยู่

    ตรรกะใน batch เขียนเทสต์ไม่ได้ ความผิดพลาดจึงไปโผล่บนเครื่องผู้ใช้
    """
    from pathlib import Path

    bat = Path(__file__).resolve().parent.parent / "scripts" / "sync.bat"
    text = "\n".join(
        ln for ln in bat.read_text(encoding="utf-8").splitlines()
        if not ln.strip().lower().startswith("rem"))

    assert "src.cli sync" in text or "src.sync" in text, "ต้องเรียก python"
    for forbidden in ("git pull", "git checkout", "git commit", "for /f", "goto"):
        assert forbidden not in text, "ยังมีตรรกะ {} ค้างอยู่ใน .bat".format(forbidden)


def test_cli_knows_the_step():
    from src.cli import STEPS
    assert "sync" in {name for name, _m, _d in STEPS}


# ===========================================================================
# 4. ชื่อไฟล์ภาษาไทยที่ git หนีอักขระให้
# ===========================================================================

def test_git_quoted_thai_filename_is_still_recognised():
    """
    🔴 git หนีอักขระที่ไม่ใช่ ASCII แล้วครอบด้วยเครื่องหมายคำพูด

    เคสจริง 1 ธ.ค. 2569: conflict ที่ figures/คำอธิบายรูป.md
    git diff --name-only คืนค่ามาเป็น

        "figures/\\340\\270\\204\\340\\270\\263\\340\\270\\255..."

    ชื่อจึงไม่ขึ้นต้นด้วย figures/ โค้ดเลยคิดว่าเป็นซอร์สโค้ด แล้วหยุด
    ทั้งที่เป็นไฟล์ผลที่แก้ conflict ให้เองได้

    ผลคือผู้ใช้ติดค้างอยู่กลาง merge โดยไม่มีทางไปต่อ
    """
    quoted = ('"figures/\\340\\270\\204\\340\\270\\263\\340\\270\\255'
              '\\340\\270\\230\\340\\270\\264\\340\\270\\232\\340\\270\\262'
              '\\340\\270\\242\\340\\270\\243\\340\\270\\271\\340\\270\\233.md"')
    assert is_generated(quoted), "ต้องรู้ว่าเป็นไฟล์ใน figures/"


def test_quoted_source_path_still_stops_everything():
    """ชื่อไฟล์โค้ดที่ถูกครอบด้วยเครื่องหมายคำพูด ก็ยังต้องหยุด"""
    assert not is_generated('"src/figures.py"')
    _auto, stop = classify_conflicts(['"src/figures.py"',
                                      "data/processed/ranking.csv"])
    assert stop == ['"src/figures.py"']


def test_unquoting_handles_escaped_characters():
    """ถอดรหัสที่ git ใช้ได้ถูกต้อง ทั้งเลขฐานแปดและอักขระหนี"""
    from src.sync import unquote_git_path

    assert unquote_git_path("src/figures.py") == "src/figures.py"
    assert unquote_git_path('"figures/\\340\\270\\204.md"').startswith("figures/")
    assert unquote_git_path('"a\\"b.txt"') == 'a"b.txt'
    assert unquote_git_path('"tab\\there.txt"') == "tab\there.txt"
