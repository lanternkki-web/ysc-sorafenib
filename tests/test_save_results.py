# -*- coding: utf-8 -*-
"""
ชุดทดสอบ src/save_results.py — บันทึกผลการทดลองขึ้น GitHub

🔴 เคสจริง 5 ธ.ค. 2569 — ผลการทดลอง 810 งานค้างอยู่เครื่องเดียวโดยไม่รู้ตัว

    [4/4] ส่งขึ้น GitHub
     ! [rejected]  main -> main (fetch first)
    [หยุด] push ไม่สำเร็จ

ผู้ใช้รันซ้ำ คราวนี้ได้

    [2/4] เพิ่มไฟล์ผลการทดลอง
           ไม่มีอะไรเปลี่ยนแปลงตั้งแต่ครั้งที่แล้ว ไม่ต้องบันทึกซ้ำ

แล้วสคริปต์จบทันทีโดยไม่ลอง push อีกเลย ข้อความอ่านเหมือนทุกอย่างเรียบร้อย
ทั้งที่คอมมิตจากรอบแรกยังค้างอยู่ และ GitHub ยังมีผลเก่าอยู่ 437 งาน
"""

from __future__ import annotations

import subprocess

import pytest


class FakeGit:
    def __init__(self, ahead=0, push_rc=0, pull_rc=0, has_staged=True):
        self.calls: list[tuple[str, ...]] = []
        self.ahead = ahead
        self.push_rc = push_rc
        self.pull_rc = pull_rc
        self.has_staged = has_staged

    def __call__(self, *args, check=False):
        self.calls.append(args)
        out, rc = "", 0
        if args[:2] == ("rev-list", "--count"):
            out = "{}\n".format(self.ahead)
        elif args[:2] == ("diff", "--cached"):
            rc = 0 if not self.has_staged else 1   # quiet: 0 = ไม่มีอะไรค้าง
        elif args[0] == "push":
            rc = self.push_rc
        elif args[0] == "pull":
            rc = self.pull_rc
        return subprocess.CompletedProcess(list(args), rc, out, "")

    def words(self):
        return [a[0] for a in self.calls]


def test_pushes_even_when_there_is_nothing_new_to_commit(monkeypatch, capsys):
    """
    🔴 หัวใจของบั๊ก — ไม่มีอะไรใหม่ให้คอมมิต ไม่ได้แปลว่าไม่มีอะไรให้ส่ง

    คอมมิตจากรอบก่อนที่ push ไม่สำเร็จ ยังค้างอยู่เสมอ
    """
    from src import save_results

    fake = FakeGit(ahead=2, has_staged=False)
    monkeypatch.setattr(save_results, "_git", fake)
    monkeypatch.setattr(save_results, "run_tests", lambda: True)

    assert save_results.main(["--skip-tests"]) == 0
    assert "push" in fake.words(), "ไม่มีอะไรใหม่ให้คอมมิต แล้วไม่ลอง push เลย"

    text = capsys.readouterr().out
    assert "2" in text, "ควรบอกว่ามีกี่คอมมิตที่ค้างอยู่"


def test_pulls_before_pushing(monkeypatch):
    """
    push ถูกปฏิเสธเพราะ GitHub มีงานที่เครื่องนี้ยังไม่มี ต้องดึงมาก่อน
    ไม่ใช่บอกให้ผู้ใช้ไปเช็กอินเทอร์เน็ต ซึ่งเป็นคำแนะนำที่ผิดสาเหตุ
    """
    from src import save_results

    fake = FakeGit(ahead=1)
    monkeypatch.setattr(save_results, "_git", fake)

    save_results.main(["--skip-tests"])

    words = fake.words()
    assert "pull" in words and "push" in words
    assert words.index("pull") < words.index("push")


def test_a_failed_push_is_reported_as_not_saved(monkeypatch, capsys):
    """
    🔴 ต้องบอกตรง ๆ ว่าผลยังไม่ขึ้น GitHub

    ข้อความที่กำกวมทำให้ผู้ใช้เดินจากไปโดยคิดว่าปลอดภัยแล้ว
    """
    from src import save_results

    fake = FakeGit(ahead=3, push_rc=1)
    monkeypatch.setattr(save_results, "_git", fake)

    assert save_results.main(["--skip-tests"]) == 1
    text = capsys.readouterr().out
    assert "ยังไม่ได้ขึ้น GitHub" in text


def test_nothing_to_commit_and_nothing_ahead_is_a_clean_success(monkeypatch, capsys):
    from src import save_results

    fake = FakeGit(ahead=0, has_staged=False)
    monkeypatch.setattr(save_results, "_git", fake)

    assert save_results.main(["--skip-tests"]) == 0
    text = capsys.readouterr().out
    assert "ตรงกับ GitHub" in text


def test_the_bat_file_only_calls_python():
    """
    🔴 ตรรกะต้องอยู่ใน Python ที่เขียนเทสต์ได้

    บทเรียนเดียวกับ sync.bat เมื่อ 1 ธ.ค. 2569 ที่ตรรกะใน batch พังบนเครื่องจริง
    และไม่มีทางเขียนเทสต์ดักไว้ได้เลย
    """
    from pathlib import Path

    text = Path("scripts/save-results.bat").read_text(encoding="utf-8-sig")
    for forbidden in ("git push", "git commit", "git add", "goto ", "for /f"):
        assert forbidden not in text, "ยังมีตรรกะ {} อยู่ในไฟล์ .bat".format(forbidden)
    assert "python -m src.cli save-results" in text


def test_cli_knows_the_step():
    from src.cli import STEPS

    assert any(name == "save-results" for name, _m, _d in STEPS)


# ===========================================================================
# 🔴 กันไม่ให้ทับผลที่คนอื่นส่งขึ้นไปแล้ว
# ===========================================================================

def test_fewer_scores_than_github_is_refused():
    """
    🔴 เคสจริง 5 ธ.ค. 2569 — เกือบทับผล docking 373 งานของอีกเครื่อง

    ฐานข้อมูลในเครื่องหนึ่งมีคะแนน B-RAF 437 งาน ส่วนบน GitHub มี 810
    เพราะอีกเครื่องรันต่อแล้วส่งขึ้นไปก่อน ถ้าเครื่องแรกคอมมิตทับไป
    ผลที่คำนวณไปแล้วราว 12 CPU-hours จะหายโดยไม่มีอะไรฟ้องเลย
    เพราะ git มองว่าไฟล์ .sqlite เป็นก้อนไบนารีก้อนเดียว

    จำนวนคะแนนมีแต่เพิ่มขึ้น ไม่มีวันลดลงเอง การที่น้อยลงแปลว่ากำลัง
    จะทับของใหม่ด้วยของเก่าเสมอ
    """
    from src.save_results import shrinking_receptors

    shrink = shrinking_receptors(
        local={"braf_1uwh": 437, "craf_model": 4012},
        remote={"braf_1uwh": 810, "craf_model": 4012})

    assert shrink == [("braf_1uwh", 437, 810)]


def test_more_or_equal_scores_is_fine():
    from src.save_results import shrinking_receptors

    assert shrinking_receptors(
        local={"braf_1uwh": 825, "craf_model": 4012},
        remote={"braf_1uwh": 810, "craf_model": 4012}) == []


def test_a_receptor_only_this_machine_has_is_fine():
    """receptor ใหม่ที่ยังไม่เคยส่งขึ้นไป ไม่ใช่การทับของเก่า"""
    from src.save_results import shrinking_receptors

    assert shrinking_receptors(local={"new_one": 5}, remote={}) == []
