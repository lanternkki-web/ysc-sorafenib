# -*- coding: utf-8 -*-
"""
ชุดทดสอบ src/peek_db.py — ดูว่าไฟล์ .sqlite แต่ละไฟล์มีอะไรอยู่

ทำไมต้องมี
---------------------------------------------------------------------------
เคสจริง 3 ธ.ค. 2569: โฟลเดอร์ db ของผู้ใช้มีไฟล์ .sqlite สิบไฟล์
ชื่อ from_friend / from_github / from_mine / from_namnueng / merged /
ysc-ก่อนรวม-สำรอง / ysc-ก่อนรวมรอบ2-สำรอง / ysc
และผู้ใช้บอกเองว่า "ของฉันไม่รู้ไฟล์ชื่อไร"

การเดาแล้วรวมผิดไฟล์ทำให้ผลที่คำนวณไว้หายไปโดยไม่มีอะไรฟ้อง
"""

from __future__ import annotations

import sqlite3

import pytest

from src.errors import SetupError


def _make_db(path, receptor="braf_1uwh", n_done=3, config_hash="abc123"):
    con = sqlite3.connect(path)
    con.executescript("""
        CREATE TABLE receptors (id INTEGER PRIMARY KEY, name TEXT, target TEXT);
        CREATE TABLE jobs (id INTEGER PRIMARY KEY, receptor_id INTEGER,
                           status TEXT);
        CREATE TABLE scores (id INTEGER PRIMARY KEY, job_id INTEGER,
                             affinity REAL);
        CREATE TABLE runs (id INTEGER PRIMARY KEY, config_hash TEXT);
    """)
    con.execute("INSERT INTO receptors VALUES (1, ?, 'BRAF')", (receptor,))
    for i in range(n_done):
        con.execute("INSERT INTO jobs VALUES (?, 1, 'done')", (i + 1,))
        con.execute("INSERT INTO scores VALUES (?, ?, -9.0)", (i + 1, i + 1))
    con.execute("INSERT INTO runs VALUES (1, ?)", (config_hash,))
    con.commit()
    con.close()
    return path


def test_reports_what_each_receptor_has(tmp_path):
    from src.peek_db import peek

    p = _make_db(tmp_path / "a.sqlite", n_done=5)
    got = peek(p)

    assert got.config_hashes == {"abc123"}
    assert got.receptors == [("braf_1uwh", 5, 5)]


def test_a_missing_file_is_refused_without_creating_it(tmp_path):
    """
    🔴 ต้องไม่สร้างไฟล์เปล่าขึ้นมาเอง

    sqlite3.connect สร้างไฟล์ใหม่ให้เมื่อไม่เจอ ซึ่งเคยทำให้เข้าใจผิดว่า
    ไฟล์มีอยู่แต่ว่างเปล่า ทั้งที่ความจริงคือพิมพ์ชื่อผิด
    """
    from src.peek_db import peek

    missing = tmp_path / "ไม่มีจริง.sqlite"
    with pytest.raises(SetupError):
        peek(missing)
    assert not missing.exists(), "สร้างไฟล์เปล่าขึ้นมา"


def test_the_table_marks_the_file_the_pipeline_uses(tmp_path):
    """
    ผู้ใช้ถามตรง ๆ ว่า "ของฉันไฟล์ไหน" คำตอบคือไฟล์ที่ config ชี้อยู่
    ต้องทำเครื่องหมายให้เห็นชัด ไม่ใช่ให้เดาเอง
    """
    from src.peek_db import format_table

    text = format_table([
        (str(tmp_path / "ysc.sqlite"), None),
        (str(tmp_path / "from_friend.sqlite"), None),
    ], active=str(tmp_path / "ysc.sqlite"))

    assert "ไฟล์ที่ไปป์ไลน์ใช้อยู่" in text


def test_cli_knows_the_step():
    from src.cli import STEPS

    assert any(name == "peek-db" for name, _m, _d in STEPS)
