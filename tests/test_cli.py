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


# ===========================================================================
# 🔴 doctor ต้องอธิบายปัญหา ไม่ใช่สร้างปัญหาเพิ่ม
#
# เหตุที่เกิดจริง 25 พ.ย. 2026: ผู้ใช้เปิด Miniforge Prompt ซึ่งเข้า (base)
# ให้อัตโนมัติ แล้วรัน doctor ได้ผลคือ
#   - ตารางบอกว่าแพ็กเกจขาดหลายตัว  (ถูกต้อง แต่ไม่บอกว่าทำไม)
#   - แล้ว traceback ยาวจบด้วย ModuleNotFoundError: No module named 'yaml'
#     เพราะ doctor เองต้อง import yaml เพื่ออ่าน config
#
# doctor คือเครื่องมือที่มีไว้วินิจฉัยปัญหาแบบนี้โดยเฉพาะ การที่มันพังด้วย
# ปัญหาเดียวกับที่ควรวินิจฉัย ทำให้ผู้ใช้เข้าใจว่าโปรแกรมมีบั๊ก และอาจไป
# ไล่ติดตั้งแพ็กเกจใหม่ทั้งที่ของมีอยู่แล้วใน environment อื่น
# ===========================================================================

import importlib.metadata as _md                       # noqa: E402


class _BlockPackages:
    """ทำให้แพ็กเกจที่ระบุดูเหมือนไม่ได้ติดตั้ง"""

    def __init__(self, names):
        self.names = set(names)
        self.real = _md.version

    def __enter__(self):
        def fake(name):
            if name in self.names:
                raise _md.PackageNotFoundError(name)
            return self.real(name)
        _md.version = fake
        return self

    def __exit__(self, *exc):
        _md.version = self.real
        return False


def test_doctor_reports_the_conda_environment(capsys):
    """ต้องบอกเสมอว่าตอนนี้อยู่ environment ไหน ไม่ต้องรอให้พังก่อน"""
    from src.cli import run_doctor
    run_doctor([])
    out = capsys.readouterr().out
    assert "conda env" in out


def test_doctor_names_the_fix_when_many_packages_missing(capsys, monkeypatch):
    """
    🔴 แพ็กเกจขาดทั้งแผง = ยืนผิด environment ไม่ใช่ติดตั้งไม่ครบ
    ต้องบอกคำสั่งที่แก้ได้จริง ไม่ใช่บอกแค่ว่าขาดอะไรบ้าง
    """
    from src.cli import PROJECT_ENV_NAME, run_doctor
    monkeypatch.setenv("CONDA_DEFAULT_ENV", "base")
    with _BlockPackages({"rdkit", "meeko", "crem", "pyyaml", "pytest"}):
        code = run_doctor([])
    out = capsys.readouterr().out
    assert code == 1
    assert "conda activate {}".format(PROJECT_ENV_NAME) in out
    assert "conda env list" in out          # เผื่อเครื่องนั้นตั้งชื่ออื่น
    assert "base" in out                    # บอกด้วยว่าตอนนี้อยู่ที่ไหน


def test_doctor_does_not_traceback_without_yaml(capsys, monkeypatch):
    """
    🔴 ขาดแค่ yaml ตัวเดียว (ไม่เข้าเกณฑ์ "ผิด environment") ก็ยังต้องไม่ traceback

    จำลองให้ตรงกับของจริง: src/db.py มี `import yaml` อยู่บรรทัดบน ๆ
    เมื่อ doctor สั่ง `from .db import config_hash, load_config`
    Python จะรัน src/db.py ใหม่แล้วล้มที่ import yaml -> ImportError

    ต้องลบ src.db ออกจาก sys.modules ก่อน ไม่งั้นมันใช้ของที่ import ไว้แล้ว
    แล้วเทสต์จะผ่านโดยไม่ได้ทดสอบอะไรเลย
    """
    import builtins
    import sys as _s

    from src.cli import run_doctor
    monkeypatch.setenv("CONDA_DEFAULT_ENV", "ysc")
    monkeypatch.delitem(_s.modules, "src.db", raising=False)
    monkeypatch.delitem(_s.modules, "yaml", raising=False)

    real_import = builtins.__import__

    def no_yaml(name, *a, **k):
        if name == "yaml":
            raise ImportError("No module named 'yaml'", name="yaml")
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", no_yaml)
    with _BlockPackages({"pyyaml"}):
        code = run_doctor([])            # ต้องไม่โยน exception ออกมา
    out = capsys.readouterr().out
    assert code == 1
    assert "yaml" in out
    assert "Traceback" not in out


def test_doctor_still_reports_config_hash_when_healthy(capsys):
    """environment ปกติต้องทำงานเหมือนเดิมทุกอย่าง"""
    from src.cli import run_doctor
    run_doctor([])
    out = capsys.readouterr().out
    assert "config hash" in out
    assert "ผิด environment" not in out


# ===========================================================================
# ผลลัพธ์ภาษาไทยต้องไม่พังเมื่อส่งผ่าน pipe หรือเขียนลงไฟล์
# ===========================================================================

def test_thai_output_survives_a_non_utf8_console(tmp_path):
    """
    🔴 ส่งผลผ่าน pipe บน Windows แล้วต้องไม่พัง

    เคสจริง: ผู้ใช้รัน `python -m src.cli status | more` บน Windows
    พอ stdout ไม่ใช่หน้าจอ Python จะเลิกใช้ UTF-8 แล้วกลับไปใช้ encoding
    ของเครื่อง (cp1252 ในเครื่องภาษาไทย/อังกฤษ) ซึ่งเขียนอักษรไทยไม่ได้

        UnicodeEncodeError: 'charmap' codec can't encode characters
        in position 0-10: character maps to <undefined>

    ได้ traceback หกบรรทัดแทนผลลัพธ์ และกระทบทุกการใช้งานที่ไม่ใช่หน้าจอตรง ๆ
    ทั้ง `| more`, `> ไฟล์.txt` และการส่งต่อให้โปรแกรมอื่น
    ซึ่งเป็นวิธีที่ผู้ใช้ต้องใช้เวลาจะเก็บผลไว้ส่งให้คนอื่นดู

    ทั้งโปรแกรมพูดภาษาไทย การปล่อยให้พังแบบนี้เท่ากับใช้ redirect ไม่ได้เลย
    """
    import os
    import subprocess
    import sys
    from pathlib import Path

    repo = Path(__file__).resolve().parent.parent
    env = dict(os.environ, PYTHONIOENCODING="cp1252")

    proc = subprocess.run(
        [sys.executable, "-m", "src.cli"],
        capture_output=True, cwd=str(repo), env=env, timeout=120)

    err = proc.stderr.decode("utf-8", errors="replace")
    assert "UnicodeEncodeError" not in err, err[-800:]
    assert proc.returncode == 0

    out = proc.stdout.decode("utf-8", errors="replace")
    assert "ขั้นตอน" in out, "ข้อความไทยต้องออกมาครบ ไม่ใช่กลายเป็น ?"


def test_thai_output_can_be_redirected_to_a_file(tmp_path):
    """เขียนผลลงไฟล์แล้วต้องอ่านกลับมาเป็นภาษาไทยได้ ไม่ใช่ ?????"""
    import os
    import subprocess
    import sys
    from pathlib import Path

    repo = Path(__file__).resolve().parent.parent
    env = dict(os.environ, PYTHONIOENCODING="cp1252")
    target = tmp_path / "out.txt"

    with open(target, "wb") as fh:
        proc = subprocess.run(
            [sys.executable, "-m", "src.cli"],
            stdout=fh, stderr=subprocess.PIPE, cwd=str(repo), env=env, timeout=120)

    assert proc.returncode == 0, proc.stderr.decode("utf-8", errors="replace")
    assert "ขั้นตอน" in target.read_text(encoding="utf-8")


def test_save_results_script_keeps_the_figures():
    """
    🔴 สคริปต์บันทึกผลต้องเก็บโฟลเดอร์ figures ด้วย

    เคสจริง: รัน `figures --all` ได้รูปครบ 9 รูปรวม fig_evaluation ที่เพิ่ง
    วัดได้ครั้งแรก แล้วรัน save-results.bat ซึ่งรายงานว่า "เรียบร้อย"
    แต่รูปไม่ได้ขึ้น GitHub เลยสักรูป เพราะสคริปต์ git add เฉพาะ
    db/, data/processed, VERSION, README.md และ docs

    รูปคือผลการทดลองเหมือนกัน และเป็นของที่จะเอาไปทำโปสเตอร์โดยตรง
    การที่มันมีอยู่แค่ในเครื่องเดียวคือความเสี่ยงแบบเดียวกับที่สคริปต์นี้
    ถูกเขียนขึ้นมาเพื่อป้องกันตั้งแต่แรก
    """
    from pathlib import Path

    script = Path(__file__).resolve().parent.parent / "scripts" / "save-results.bat"
    text = script.read_text(encoding="utf-8")

    adds = [ln.strip() for ln in text.splitlines()
            if ln.strip().startswith("git add") or " git add " in ln]
    joined = "\n".join(adds)

    assert "figures" in joined, "ต้อง git add figures ด้วย\n" + joined
    assert "db/ysc.sqlite" in joined, "ต้องยังเก็บฐานข้อมูลอยู่"
    assert "data/processed" in joined, "ต้องยังเก็บไฟล์ผลลัพธ์อยู่"


def test_sync_script_commits_results_before_pulling():
    """
    🔴 สคริปต์ sync ต้อง commit ไฟล์ผลก่อน pull

    เคสจริงที่เกิดซ้ำสองครั้ง: ไฟล์ผล (db/ysc.sqlite, data/processed/*.json)
    ถูกเก็บใน git โดยตั้งใจ เพื่อให้มีสำเนาบน GitHub แต่ทุกครั้งที่รันคำสั่ง
    ไฟล์เหล่านี้ถูกเขียนทับ แล้ว git pull จะถูกยกเลิก

        error: Your local changes to the following files would be
               overwritten by merge

    ผู้ใช้จึงยังรันโค้ดเก่าอยู่โดยไม่รู้ตัว แล้วรายงานผลจากโค้ดเวอร์ชันเก่า
    ซึ่งอันตรายกว่าการพังตรง ๆ เพราะไม่มีอะไรฟ้อง

    การ commit ก่อน pull ปลอดภัยกว่าการลบทิ้งหรือ stash เพราะไม่มีอะไรหาย
    """
    from pathlib import Path

    script = Path(__file__).resolve().parent.parent / "scripts" / "sync.bat"
    assert script.exists(), "ต้องมี scripts/sync.bat"
    # ดูเฉพาะคำสั่งจริง ไม่เอาบรรทัดคอมเมนต์ (REM) ซึ่งพูดถึงคำสั่งเหล่านี้ด้วย
    text = "\n".join(
        ln for ln in script.read_text(encoding="utf-8").splitlines()
        if not ln.strip().lower().startswith("rem"))

    i_add = text.find("git add")
    i_commit = text.find("git commit")
    i_pull = text.find("git pull")
    assert i_add != -1 and i_commit != -1 and i_pull != -1, "ต้องมีครบทั้งสามคำสั่ง"
    assert i_add < i_commit < i_pull, "ต้อง add แล้ว commit ก่อน pull"

    assert "git reset --hard" not in text, "ห้ามล้างงานของผู้ใช้ทิ้ง"

    # ห้ามทิ้งไฟล์ที่ยังไม่ได้เก็บ — เช็คที่ "ก่อน commit" ไม่ใช่ห้ามทั้งไฟล์
    # เพราะหลัง commit แล้ว git checkout --theirs ใช้แก้ conflict ได้อย่างปลอดภัย
    # งานของผู้ใช้ถูกเก็บไว้ในคอมมิตเรียบร้อยแล้ว ไม่มีอะไรหาย
    before_commit = text[:i_commit]
    assert "git checkout" not in before_commit, \
        "ห้ามทิ้งไฟล์ผลก่อนที่จะ commit เก็บไว้"


def test_sync_script_resolves_conflicts_only_in_generated_files():
    """
    🔴 conflict ในไฟล์ผลที่สร้างใหม่ได้ ต้องแก้ให้อัตโนมัติ
       แต่ conflict ในซอร์สโค้ดต้องหยุดให้คนดู

    เคสจริง 1 ธ.ค. 2569: sync.bat commit ผลของผู้ใช้ก่อน pull ตามที่ออกแบบ
    แล้วเจอ CONFLICT ที่ data/processed/ml_benchmark.json เพราะทั้งสองฝั่ง
    รันคำสั่งเดียวกันแล้วได้ไฟล์คนละเวอร์ชัน

        CONFLICT (content): Merge conflict in data/processed/ml_benchmark.json

    ไฟล์นี้เป็นผลลัพธ์ที่คำสั่งเขียนทับใหม่ทุกครั้งที่รัน การให้ผู้ใช้มานั่ง
    แก้ conflict ด้วยมือจึงไม่มีประโยชน์ และผู้ใช้ไม่มีทางรู้ว่าต้องเลือกฝั่งไหน

    แต่ conflict ในไฟล์ซอร์สโค้ดเป็นคนละเรื่อง ต้องหยุดเสมอ
    """
    from pathlib import Path

    script = Path(__file__).resolve().parent.parent / "scripts" / "sync.bat"
    text = "\n".join(
        ln for ln in script.read_text(encoding="utf-8").splitlines()
        if not ln.strip().lower().startswith("rem"))

    assert "--theirs" in text or "checkout --theirs" in text, \
        "ต้องแก้ conflict ของไฟล์ผลโดยเอาฝั่งที่ดึงมา"
    assert "data/processed" in text, "ต้องระบุขอบเขตว่าแก้เฉพาะไฟล์ผล"
    assert "diff --name-only --diff-filter=U" in text, \
        "ต้องดูรายชื่อไฟล์ที่ conflict ก่อน ไม่ใช่เหมาเอาทั้งหมด"
    assert "git merge --abort" in text or "หยุด" in text, \
        "ถ้า conflict ไม่ได้อยู่แค่ในไฟล์ผล ต้องหยุด"
