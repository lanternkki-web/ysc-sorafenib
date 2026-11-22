# -*- coding: utf-8 -*-
"""
ชุดทดสอบ src/cli.py

CLI รวมเป็นประตูเดียวที่ผู้ใช้เรียก ถ้าพังหรือส่งต่ออาร์กิวเมนต์ผิด
ผู้ใช้จะติดตั้งแต่คำสั่งแรกโดยไม่รู้ว่าปัญหาอยู่ตรงไหน
"""

from __future__ import annotations

import pytest

from src.cli import STEPS, dispatch, main


def test_help_lists_every_step(capsys):
    """พิมพ์เปล่า ๆ ต้องเห็นทุกขั้นตอนเรียงตามลำดับที่ต้องทำ"""
    assert main([]) == 0
    out = capsys.readouterr().out
    for name, _module, _desc in STEPS:
        assert name in out, name


def test_help_shows_two_machine_example(capsys):
    """ตัวอย่างการแบ่งงานสองเครื่องต้องอยู่ในข้อความช่วยเหลือ"""
    main([])
    out = capsys.readouterr().out
    assert "--shard 0 --of 2" in out
    assert "--shard 1 --of 2" in out


def test_unknown_command_is_rejected_with_help(capsys):
    """คำสั่งที่พิมพ์ผิดต้องบอกว่ามีอะไรให้ใช้บ้าง ไม่ใช่ traceback"""
    assert main(["ไม่มีคำสั่งนี้"]) == 2
    out = capsys.readouterr().out
    assert "ไม่รู้จักขั้นตอน" in out
    assert "generate" in out


def test_dock_is_mapped_to_worker_run(monkeypatch):
    """
    🔴 'dock' ของ CLI รวม ต้องถูกแปลงเป็น 'run' ของ src.worker

    ถ้าส่งต่อผิด ผู้ใช้จะได้ error ว่าไม่รู้จัก subcommand
    ทั้งที่พิมพ์ตามสเปกถูกต้องแล้ว
    """
    captured = {}

    def fake_worker_main(argv):
        captured["argv"] = list(argv)
        return 0

    import src.worker
    monkeypatch.setattr(src.worker, "main", fake_worker_main)

    assert dispatch("dock", ["--shard", "0", "--of", "2"]) == 0
    assert captured["argv"] == ["run", "--shard", "0", "--of", "2"]


@pytest.mark.parametrize("command", ["enqueue", "status"])
def test_worker_subcommands_pass_through(command, monkeypatch):
    captured = {}

    def fake_worker_main(argv):
        captured["argv"] = list(argv)
        return 0

    import src.worker
    monkeypatch.setattr(src.worker, "main", fake_worker_main)

    dispatch(command, ["--config", "x.yaml"])
    assert captured["argv"][0] == command
    assert "--config" in captured["argv"]


@pytest.mark.parametrize("command,module_name,func", [
    ("generate", "src.generate", "main"),
    ("select", "src.select", "main"),
    ("etl-chembl", "src.etl_chembl", "main"),
    ("benchmark", "src.benchmark", "main"),
    ("complexity", "src.rank", "main"),
])
def test_each_step_reaches_its_module(command, module_name, func, monkeypatch):
    """ทุกขั้นตอนต้องส่งอาร์กิวเมนต์ไปถึงโมดูลที่รับผิดชอบครบถ้วน"""
    import importlib
    captured = {}

    def fake_main(argv):
        captured["argv"] = list(argv)
        return 0

    module = importlib.import_module(module_name)
    monkeypatch.setattr(module, func, fake_main)

    assert dispatch(command, ["--config", "test.yaml"]) == 0
    assert captured["argv"] == ["--config", "test.yaml"]


def test_every_listed_step_can_be_dispatched(monkeypatch):
    """
    ทุกขั้นตอนที่อยู่ในสารบัญต้องส่งต่อได้จริง

    กันกรณีเพิ่มชื่อลงสารบัญแล้วลืมเขียนทางส่งต่อ ซึ่งผู้ใช้จะเจอ
    ValueError กลางทางแทนที่จะได้ข้อความที่เข้าใจได้
    """
    import importlib

    for name, module_name, _desc in STEPS:
        module = importlib.import_module(module_name)
        monkeypatch.setattr(module, "main", lambda argv: 0)
        dispatch(name, [])        # ต้องไม่โยน ValueError


# ===========================================================================
# คำสั่งตรวจสภาพแวดล้อม
# ===========================================================================

@pytest.mark.parametrize("a,b,same", [
    ("2026.09.1", "2026.9.1", True),     # pip ตัดศูนย์นำหน้าออก = เวอร์ชันเดียวกัน
    ("0.8.0", "0.8.0", True),
    ("1.2.7", "1.2.70", False),
    ("2.1.0", "2.1.1", False),
    ("0.3.2", "0.03.2", True),
])
def test_version_comparison_ignores_leading_zeros(a, b, same):
    """
    🔴 ต้องเทียบเวอร์ชันตามความหมาย ไม่ใช่เทียบตัวอักษร

    ถ้าเทียบเป็นสตริง "2026.09.1" กับ "2026.9.1" จะบอกว่าไม่ตรง
    ทั้งที่เป็นเวอร์ชันเดียวกัน พอขึ้นคำเตือนผิดบ่อย ๆ ผู้ใช้จะเลิกเชื่อ
    คำเตือนของเรา ซึ่งอันตรายกว่าไม่มีคำเตือนเลย
    """
    from src.cli import normalize_version
    assert (normalize_version(a) == normalize_version(b)) is same


def test_doctor_runs_and_reports(capsys):
    """doctor ต้องรันได้และรายงานผล ไม่ว่าสภาพแวดล้อมจะครบหรือไม่"""
    from src.cli import run_doctor

    code = run_doctor([])
    out = capsys.readouterr().out
    assert "ตรวจสภาพแวดล้อม" in out
    assert "rdkit" in out
    assert code in (0, 1)


def test_doctor_checks_config_hash(capsys):
    """
    doctor ต้องแสดง config hash เพื่อให้เทียบสองเครื่องได้

    CLAUDE.md กำหนดว่าสองเครื่องต้องใช้ config เหมือนกันทุกตัวอักษร
    การเทียบด้วยตาไม่น่าเชื่อถือ แต่เทียบ hash ทำได้ในวินาทีเดียว
    """
    from src.cli import run_doctor

    run_doctor([])
    out = capsys.readouterr().out
    assert "config hash" in out
    assert "ต้องตรงกันทั้งสองเครื่อง" in out


# ===========================================================================
# ข้อผิดพลาดที่เกิดจากลำดับการใช้งาน ไม่ใช่บั๊ก
# ===========================================================================

def test_setup_error_is_shown_without_a_traceback(capsys, monkeypatch):
    """
    ผู้ใช้ที่ยังไม่ได้รันขั้นตอนก่อนหน้า ต้องได้ข้อความที่อ่านรู้เรื่อง
    ไม่ใช่ traceback เต็มจอ

    traceback บอกว่า "โปรแกรมพัง" ทั้งที่ความจริงคือ "ยังไม่ได้ทำขั้นก่อนหน้า"
    ซึ่งคนละเรื่องกัน คนที่เพิ่งตั้งเครื่องใหม่จะคิดว่าโค้ดเสียแล้วหยุดทำ
    ทั้งที่แค่ต้องรันอีกคำสั่งก่อน
    """
    import importlib

    from src.errors import SetupError

    module = importlib.import_module("src.generate")

    def raise_setup_error(argv):
        raise SetupError("ยังไม่มี receptor ในฐานข้อมูล — รัน enqueue ก่อน")

    monkeypatch.setattr(module, "main", raise_setup_error)

    code = main(["generate"])
    out = capsys.readouterr().out

    assert code == 1
    assert "ยังไม่มี receptor" in out
    assert "enqueue" in out
    assert "Traceback" not in out


def test_real_bugs_are_not_swallowed(monkeypatch):
    """
    ข้อผิดพลาดที่ไม่ได้ตั้งใจ ต้องโยนออกมาตามปกติพร้อม traceback

    ถ้าดักทุกข้อผิดพลาดแล้วพิมพ์สวย ๆ บั๊กจริงจะถูกกลบจนหาไม่เจอ
    ซึ่งแย่กว่า traceback น่าเกลียดมาก
    """
    import importlib

    module = importlib.import_module("src.generate")

    def raise_real_bug(argv):
        raise RuntimeError("บั๊กจริงที่ไม่ได้ตั้งใจ")

    monkeypatch.setattr(module, "main", raise_real_bug)

    with pytest.raises(RuntimeError, match="บั๊กจริง"):
        main(["generate"])
