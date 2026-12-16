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
    """
    ตัวอย่างการแบ่งงานสองเครื่องต้องอยู่ในข้อความช่วยเหลือ

    🔴 ตัวอย่างเปลี่ยนจาก --shard เป็น --selected-by
    ------------------------------------------------------------------
    --shard 0 --of 2 ใช้ได้ต่อเมื่อคิวของสองเครื่องเหมือนกันทุก id
    ซึ่งในงานจริงไม่เป็นอย่างนั้น เพราะมีการเข้าคิวงานชุดใหม่เพิ่มเรื่อย ๆ
    งานที่มีแค่ในคิวของเครื่องหนึ่งจะไม่มีเครื่องไหนรับไปทำเลย
    ข้อความช่วยเหลือจึงต้องเตือนข้อจำกัดนี้ไว้ ไม่ใช่โชว์เฉพาะคำสั่ง
    """
    main([])
    out = capsys.readouterr().out
    assert "--selected-by" in out
    assert "--shard 0 --of 2" in out, "ยังต้องบอกว่าวิธีเดิมมีอยู่"
    assert "ไม่มีเครื่องไหนรับไปทำ" in out, "ต้องเตือนข้อจำกัดของ --shard"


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

    🔴 ข้อความที่เข้าใจได้ = SetupError ซึ่ง main() ดักแล้วพิมพ์สวย ๆ
    ------------------------------------------------------------------
    เทสต์นี้จึงต้องแยกสองอย่างออกจากกัน ไม่ใช่ล้มทุกข้อยกเว้น
      - ValueError      -> ลืมเขียนทางส่งต่อ หรือส่งต่อไปแล้วพัง = บั๊ก
      - SetupError      -> ขั้นตอนนั้นบอกผู้ใช้ว่ายังทำขั้นก่อนหน้าไม่ครบ = โอเค
    บางขั้นตอนส่งต่อไปฟังก์ชันที่ไม่ใช่ main เช่น al-multiseed เรียก
    cascade.main_multiseed การ monkeypatch main จึงไม่ได้ปิดมัน โค้ดจริงจะรัน
    แล้วโยน SetupError ออกมา (ยังไม่ได้ระบุ --receptor) ซึ่งเป็นข้อความที่
    เข้าใจได้ตามสัญญา ไม่ใช่ ValueError ที่ต้องกัน
    """
    import importlib

    from src.errors import SetupError

    for name, module_name, _desc in STEPS:
        module = importlib.import_module(module_name)
        monkeypatch.setattr(module, "main", lambda argv: 0)
        try:
            dispatch(name, [])
        except SetupError:
            pass                  # ข้อความที่เข้าใจได้ — เป็นไปตามสัญญา
        except ValueError as exc:  # ลืมทางส่งต่อ/ส่งต่อแล้วพัง = บั๊ก
            pytest.fail(
                "ขั้นตอน {!r} โยน ValueError กลางทางแทนข้อความที่เข้าใจได้: {}"
                .format(name, exc))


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
    🔴 การบันทึกผลต้องเก็บโฟลเดอร์ figures ด้วย

    เคสจริง: รัน figures --all ได้รูปครบรวม fig_evaluation ที่เพิ่งวัดได้
    ครั้งแรก แล้วรันบันทึกผลซึ่งรายงานว่า "เรียบร้อย" แต่รูปไม่ได้ขึ้น
    GitHub เลยสักรูป เพราะเก็บเฉพาะ db/, data/processed, VERSION,
    README.md และ docs

    รูปคือผลการทดลองเหมือนกัน และเป็นของที่จะเอาไปทำโปสเตอร์โดยตรง
    การที่มันมีอยู่แค่ในเครื่องเดียวคือความเสี่ยงแบบเดียวกับที่ขั้นตอนนี้
    ถูกเขียนขึ้นมาเพื่อป้องกันตั้งแต่แรก

    ตรรกะย้ายจาก .bat มาอยู่ใน src/save_results.py แล้วเมื่อ 5 ธ.ค. 2569
    เทสต์จึงตรวจที่นั่นแทน
    """
    from src.save_results import FILES, FOLDERS, FORCED

    assert "figures" in FOLDERS, "ไม่ได้เก็บโฟลเดอร์ figures"
    assert "data/processed" in FOLDERS
    assert "docs" in FOLDERS
    assert "db/ysc.sqlite" in FORCED, "ไม่ได้เก็บฐานข้อมูล"
    assert "VERSION" in FILES and "README.md" in FILES
def test_doctor_checks_every_library_a_step_needs():
    """
    🔴 doctor ต้องตรวจไลบรารีที่ขั้นตอนไหนก็ตามต้องใช้

    เคสจริง 1 ธ.ค. 2569: ผู้ใช้รัน conda install lightgbm xgboost แล้ว
    plotly หายไปจาก environment โดยไม่มีใครรู้ doctor จับได้เพราะมี plotly
    อยู่ในรายการ แต่ถ้าวันหนึ่ง lightgbm หรือ xgboost หายไปบ้าง
    doctor จะไม่จับ แล้วผู้ใช้จะไปเจอตอนรัน ml-benchmark ซึ่งสายไปแล้ว

    กฎคือ ทุกไลบรารีที่คำสั่งใดคำสั่งหนึ่งต้องใช้ ต้องอยู่ในรายการของ doctor
    """
    from src.cli import REQUIRED_PACKAGES

    names = {n for n, _v in REQUIRED_PACKAGES}
    for lib in ("lightgbm", "xgboost"):
        assert lib in names, \
            "{} ใช้ใน ml-benchmark แต่ doctor ไม่ตรวจ".format(lib)

    # ของเดิมต้องยังอยู่ครบ
    for lib in ("rdkit", "meeko", "crem", "matplotlib", "plotly"):
        assert lib in names, "{} หายไปจากรายการ".format(lib)


def test_version_pinned_packages_stay_pinned():
    """
    แพ็กเกจที่ตรึงเวอร์ชันไว้ต้องยังตรึงอยู่

    rdkit / meeko / crem ตรึงไว้เพราะเวอร์ชันต่างกันให้ผลคำนวณต่างกัน
    ส่วนไลบรารี ML ไม่ตรึง เพราะวิธีเทียบแบบจับคู่รับมือความต่างได้แล้ว
    """
    from src.cli import REQUIRED_PACKAGES

    pinned = {n: v for n, v in REQUIRED_PACKAGES if v is not None}
    assert set(pinned) == {"rdkit", "meeko", "crem", "dimorphite-dl"}, pinned


#: ลงผ่าน conda-forge เท่านั้น จึงอยู่ใน requirements.txt ในรูปคอมเมนต์
CONDA_ONLY = {"rdkit"}


def requirement_names(text: str) -> set[str]:
    """ชื่อแพ็กเกจจากบรรทัดที่ pip จะอ่านจริง — ไม่นับคอมเมนต์"""
    import re
    names = set()
    for line in text.splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        m = re.match(r"[A-Za-z0-9._-]+", line)
        if m:
            names.add(m.group(0).lower())
    return names


def test_every_package_doctor_requires_is_in_requirements():
    """
    🔴 doctor เรียกหาแพ็กเกจที่ requirements.txt ไม่ได้บอกให้ลง

    เคสจริงบนเครื่องของเพื่อนร่วมทีม: ลงตาม requirements.txt ครบทุกบรรทัด
    แล้ว doctor ยังไม่ผ่าน เพราะขาด lightgbm กับ xgboost ซึ่งอยู่ใน
    REQUIRED_PACKAGES แต่ไม่เคยถูกเขียนลง requirements.txt เลย
    สคริปต์อัปเดตที่เรียก doctor ต่อท้ายจึงหยุดทุกครั้งโดยไม่บอกว่าต้องลงอะไร

    🔴 รุ่นแรกของเทสต์นี้ตรวจแค่ว่า "ชื่อนี้ปรากฏในไฟล์ไหม" ซึ่งไม่กัด
    ------------------------------------------------------------------
    ลองลบบรรทัด xgboost ออกแล้วเทสต์ยังผ่าน เพราะคำว่า xgboost ยังอยู่ใน
    คอมเมนต์ที่อธิบายว่าทำไมต้องมี การตรวจจึงต้องอ่านเฉพาะบรรทัดที่ pip
    จะอ่านจริง และ rdkit ที่ลงผ่าน conda-forge ต้องยกเว้นไว้ชัด ๆ
    """
    from pathlib import Path
    from src.cli import REQUIRED_PACKAGES

    have = requirement_names(Path("requirements.txt").read_text(encoding="utf-8"))
    missing = [name for name, _ in REQUIRED_PACKAGES
               if name.lower() not in have and name.lower() not in CONDA_ONLY]

    assert missing == [], (
        "doctor เรียกหาแพ็กเกจที่ requirements.txt ไม่ได้บอกให้ลง: {}\n"
        "เครื่องที่ลงตามไฟล์นี้จะรัน doctor ไม่ผ่านโดยไม่รู้ว่าขาดอะไร"
        .format(", ".join(missing)))


def test_a_name_that_only_appears_in_a_comment_does_not_count():
    """คอมเมนต์ไม่ได้ลงแพ็กเกจให้ใคร การตรวจต้องไม่นับมัน"""
    assert requirement_names("# xgboost เป็นตัวหลัก\nnumpy>=1.26\n") == {"numpy"}
