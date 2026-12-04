# -*- coding: utf-8 -*-
"""
ชุดทดสอบ src/dock.py

vina ไม่มีบนเครื่องที่พัฒนาโค้ด (เป็น Linux ส่วน vina.exe อยู่บน Windows ของผู้ใช้)
จึงใช้ "vina ปลอม" ซึ่งเป็นสคริปต์ Python ที่เขียนไฟล์ out.pdbqt หน้าตาเหมือนของจริง
ทำให้ทดสอบเส้นทางโค้ดได้ครบตั้งแต่ประกอบคำสั่งจนอ่านผลกลับมา
"""

from __future__ import annotations

import io
import sys
import textwrap
from pathlib import Path

import pytest

from src.dock import (
    DockingMode,
    LigandPrepError,
    VinaError,
    build_vina_command,
    parse_vina_pdbqt,
    read_vina_output,
    run_vina,
    smiles_to_pdbqt,
    write_ligand_pdbqt,
)


@pytest.fixture
def sorafenib(base_config) -> str:
    return base_config["chemistry"]["reference_ligand"]["smiles"]


# ตัวอย่างไฟล์ผลลัพธ์จริงของ vina (ตัดมาเฉพาะส่วนที่สำคัญ)
VINA_OUT = textwrap.dedent("""\
    MODEL 1
    REMARK VINA RESULT:     -11.384      0.000      0.000
    REMARK  Name = ligand
    ROOT
    ATOM      1  C   UNL     1      10.123  -4.567   8.901  1.00  0.00    +0.012 C
    ENDROOT
    TORSDOF 6
    ENDMDL
    MODEL 2
    REMARK VINA RESULT:     -10.201      1.432      2.887
    ROOT
    ATOM      1  C   UNL     1      10.500  -4.100   9.200  1.00  0.00    +0.012 C
    ENDROOT
    TORSDOF 6
    ENDMDL
    MODEL 3
    REMARK VINA RESULT:      -9.876      2.104      4.551
    ENDMDL
    """)


# ===========================================================================
# การเตรียมลิแกนด์
# ===========================================================================

def test_sorafenib_converts_to_pdbqt(base_config, sorafenib):
    """
    ซอราเฟนิบต้องแปลงเป็น PDBQT ได้ และมีจำนวนอะตอมสมเหตุสมผล

    PDBQT เก็บเฉพาะไฮโดรเจนที่มีขั้ว (polar H) ไม่เก็บ H ที่ติดคาร์บอน
    จึงได้อะตอมมากกว่า 32 (อะตอมหนัก) แต่น้อยกว่าจำนวนอะตอมทั้งหมดพร้อม H
    """
    text = smiles_to_pdbqt(sorafenib, base_config)
    lines = text.splitlines()

    n_atoms = sum(1 for l in lines if l.startswith(("ATOM", "HETATM")))
    n_branch = sum(1 for l in lines if l.startswith("BRANCH"))

    assert 32 <= n_atoms <= 50, "ได้ {} อะตอม".format(n_atoms)
    assert n_branch > 0, "ซอราเฟนิบมีพันธะหมุนได้ ต้องมี BRANCH"
    assert "ROOT" in text and "TORSDOF" in text


def test_pdbqt_is_deterministic(base_config, sorafenib):
    """
    🔴 seed เดียวกันต้องได้ไฟล์เดียวกันเป๊ะ

    ถ้าโครงสร้าง 3 มิติตั้งต้นต่างกัน vina จะได้คะแนนต่างกัน
    ทำให้ทำซ้ำไม่ได้ และการทดสอบ cross-machine จะไม่มีทางได้ผลต่าง 0.0000
    """
    a = smiles_to_pdbqt(sorafenib, base_config, seed=42)
    b = smiles_to_pdbqt(sorafenib, base_config, seed=42)
    assert a == b


def test_different_seed_gives_different_conformer(base_config, sorafenib):
    a = smiles_to_pdbqt(sorafenib, base_config, seed=42)
    b = smiles_to_pdbqt(sorafenib, base_config, seed=999)
    assert a != b, "seed ต่างกันควรได้ conformer ต่างกัน"


def test_invalid_smiles_raises_clear_error(base_config):
    with pytest.raises(LigandPrepError) as exc:
        smiles_to_pdbqt("ไม่ใช่ SMILES", base_config)
    assert "อ่าน SMILES ไม่ได้" in str(exc.value)


def test_write_ligand_skips_existing_file(base_config, sorafenib, tmp_path):
    """
    ไฟล์ที่มีอยู่แล้วต้องไม่ถูกเขียนทับ — ทำให้รันซ้ำได้โดยไม่เสียเวลา

    การเตรียมลิแกนด์ 4,009 ตัวใช้เวลาพอสมควร ถ้ารันซ้ำแล้วทำใหม่หมดจะเปลืองมาก
    """
    path = tmp_path / "lig.pdbqt"
    write_ligand_pdbqt(sorafenib, path, base_config)
    first = path.read_text(encoding="utf-8")
    mtime = path.stat().st_mtime_ns

    write_ligand_pdbqt(sorafenib, path, base_config)
    assert path.read_text(encoding="utf-8") == first
    assert path.stat().st_mtime_ns == mtime, "ไม่ควรเขียนไฟล์ซ้ำ"


# ===========================================================================
# การอ่านผลลัพธ์
# ===========================================================================

def test_parses_all_modes_from_pdbqt():
    """
    อ่านคะแนนทุกท่าจากไฟล์ ไม่ใช่แค่ท่าที่ดีที่สุด

    เก็บทุกท่าไว้เพราะอาจต้องวิเคราะห์ย้อนหลังว่าคะแนนอันดับ 1 กับ 2
    ห่างกันแค่ไหน ถ้าห่างน้อยแปลว่า vina ไม่มั่นใจ
    """
    modes = parse_vina_pdbqt(VINA_OUT)

    assert len(modes) == 3
    assert modes[0].affinity == pytest.approx(-11.384)
    assert modes[0].rmsd_lb == pytest.approx(0.0)
    assert modes[1].affinity == pytest.approx(-10.201)
    assert modes[2].affinity == pytest.approx(-9.876)
    assert [m.rank for m in modes] == [1, 2, 3]


def test_best_mode_is_first_and_most_negative():
    """คะแนนยิ่งติดลบมากยิ่งจับแน่น ท่าแรกต้องเป็นท่าที่ดีที่สุดเสมอ"""
    modes = parse_vina_pdbqt(VINA_OUT)
    assert modes[0].affinity == min(m.affinity for m in modes)


def test_parse_handles_extra_whitespace_and_case():
    text = "remark   vina   result:   -8.5   0.0   0.0\n"
    modes = parse_vina_pdbqt(text)
    assert len(modes) == 1
    assert modes[0].affinity == pytest.approx(-8.5)


def test_read_output_missing_file_raises(tmp_path):
    with pytest.raises(VinaError) as exc:
        read_vina_output(tmp_path / "ไม่มีไฟล์.pdbqt")
    assert "ไม่พบไฟล์" in str(exc.value)


def test_read_output_without_results_raises(tmp_path):
    """
    ไฟล์ที่ไม่มีบรรทัดคะแนน = vina จบกลางคัน ต้องแจ้งชัด ไม่ใช่คืนค่าว่าง

    ถ้าคืนค่าว่างเงียบ ๆ งานจะถูกบันทึกว่าสำเร็จทั้งที่ไม่มีผลลัพธ์
    """
    p = tmp_path / "empty.pdbqt"
    p.write_text("MODEL 1\nENDMDL\n", encoding="utf-8")
    with pytest.raises(VinaError) as exc:
        read_vina_output(p)
    assert "REMARK VINA RESULT" in str(exc.value)


# ===========================================================================
# การประกอบคำสั่ง
# ===========================================================================

def test_command_contains_every_required_parameter():
    cmd = build_vina_command(
        vina_exe="C:/tools/vina/vina.exe",
        receptor_pdbqt="receptors/craf_model.pdbqt",
        ligand_pdbqt="lig.pdbqt",
        out_pdbqt="out.pdbqt",
        center=[43.105, -37.4, 5.92],
        size=[30, 28, 29],
        exhaustiveness=8, num_modes=9, energy_range=3, seed=42, cpu=1,
    )
    joined = " ".join(cmd)
    for flag in ["--receptor", "--ligand", "--out", "--center_x", "--center_y",
                 "--center_z", "--size_x", "--size_y", "--size_z",
                 "--exhaustiveness", "--num_modes", "--energy_range",
                 "--seed", "--cpu"]:
        assert flag in joined, flag

    assert "43.105" in joined and "-37.400" in joined
    assert cmd[cmd.index("--seed") + 1] == "42"
    assert cmd[cmd.index("--cpu") + 1] == "1"


def test_cpu_greater_than_one_is_rejected():
    """
    🔴 บังคับ --cpu 1 ที่ระดับโค้ด ไม่ใช่แค่เขียนเตือนไว้ใน config

    ถ้า cpu > 1 เธรดภายใน vina จะแย่งกันทำงาน ทำให้ลำดับการสุ่มเปลี่ยน
    ผลจึงไม่เท่ากันทุกครั้งแม้ seed เดียวกัน -> ทดสอบ cross-machine ไม่มีวันผ่าน
    """
    with pytest.raises(ValueError) as exc:
        build_vina_command(
            vina_exe="vina", receptor_pdbqt="r", ligand_pdbqt="l", out_pdbqt="o",
            center=[0, 0, 0], size=[20, 20, 20],
            exhaustiveness=8, num_modes=9, energy_range=3, seed=42, cpu=4)
    assert "ทำซ้ำ" in str(exc.value)


def test_box_must_have_three_values():
    with pytest.raises(ValueError):
        build_vina_command(
            vina_exe="vina", receptor_pdbqt="r", ligand_pdbqt="l", out_pdbqt="o",
            center=[0, 0], size=[20, 20, 20],
            exhaustiveness=8, num_modes=9, energy_range=3, seed=42, cpu=1)


# ===========================================================================
# การรัน vina (ใช้ตัวปลอม)
# ===========================================================================

def _fake_vina(tmp_path: Path, exit_code: int = 0, write_output: bool = True,
               sleep: float = 0.0) -> Path:
    """สร้างสคริปต์ที่ทำตัวเหมือน vina: รับ --out แล้วเขียนไฟล์ผลลัพธ์"""
    script = tmp_path / "fake_vina.py"
    script.write_text(textwrap.dedent('''\
        import sys, time
        args = sys.argv[1:]
        out = args[args.index("--out") + 1] if "--out" in args else None
        time.sleep({sleep})
        if {write} and out:
            with open(out, "w", encoding="utf-8") as fh:
                fh.write("""{content}""")
        print("fake vina done")
        sys.exit({code})
        ''').format(sleep=sleep, write=write_output, code=exit_code,
                    content=VINA_OUT),
        encoding="utf-8")
    return script


def test_run_vina_reads_scores_and_timing(tmp_path):
    script = _fake_vina(tmp_path)
    out = tmp_path / "out.pdbqt"
    cmd = [sys.executable, str(script), "--out", str(out)]

    result = run_vina(cmd, out, cpu_sample_interval=0.02)

    assert result.best_affinity == pytest.approx(-11.384)
    assert result.affinities == pytest.approx([-11.384, -10.201, -9.876])
    assert result.wall_seconds > 0
    assert result.returncode == 0


def test_run_vina_raises_on_nonzero_exit(tmp_path):
    script = _fake_vina(tmp_path, exit_code=3)
    out = tmp_path / "out.pdbqt"
    with pytest.raises(VinaError) as exc:
        run_vina([sys.executable, str(script), "--out", str(out)],
                 out, cpu_sample_interval=0.02)
    assert "รหัสข้อผิดพลาด 3" in str(exc.value)


def test_run_vina_raises_when_no_output_written(tmp_path):
    """vina จบปกติแต่ไม่มีไฟล์ผล = ผิดปกติ ต้องไม่ถือว่าสำเร็จ"""
    script = _fake_vina(tmp_path, write_output=False)
    out = tmp_path / "out.pdbqt"
    with pytest.raises(VinaError):
        run_vina([sys.executable, str(script), "--out", str(out)],
                 out, cpu_sample_interval=0.02)


def test_run_vina_timeout_is_reported(tmp_path):
    """
    งานที่ใช้เวลานานผิดปกติต้องถูกหยุด ไม่ปล่อยค้างกินเครื่องทั้งคืน

    เกิดได้จริงถ้า box ใหญ่เกินไปหรือโมเลกุลมีพันธะหมุนได้มากผิดปกติ
    """
    script = _fake_vina(tmp_path, sleep=30)
    out = tmp_path / "out.pdbqt"
    with pytest.raises(VinaError) as exc:
        run_vina([sys.executable, str(script), "--out", str(out)],
                 out, cpu_sample_interval=0.05, timeout=0.5)
    assert "เกินกำหนด" in str(exc.value)


def test_heartbeat_callback_fires_during_run(tmp_path):
    """callback นี้คือจังหวะที่ worker ใช้บอกฐานข้อมูลว่ายังมีชีวิตอยู่"""
    script = _fake_vina(tmp_path, sleep=0.5)
    out = tmp_path / "out.pdbqt"
    beats = []
    run_vina([sys.executable, str(script), "--out", str(out)],
             out, cpu_sample_interval=0.05,
             on_sample=lambda w, c: beats.append(w))
    assert len(beats) >= 3
    assert beats == sorted(beats)


# ===========================================================================
# 🔴 เครื่องหลับกลางคัน ไม่ใช่ความผิดของโมเลกุล
# ===========================================================================

def test_a_timeout_far_beyond_the_limit_is_reported_as_suspension():
    """
    🔴 เคสจริง 4 ธ.ค. 2569 จากล็อกของผู้ใช้

        งาน 12335 ล้มเหลว: vina ใช้เวลาเกินกำหนด (62344 วินาที)
        งาน 12335 ล้มเหลว: vina ใช้เวลาเกินกำหนด (12146 วินาที)
        งาน 12335 -8.79 kcal/mol  (393.7 วินาที CPU)

    เพดานเวลาตั้งไว้ 900 วินาที แต่รายงานว่าใช้ไป 62,344 วินาที (17 ชั่วโมง)
    เป็นไปไม่ได้ที่ vina จะรันเกินเพดานไป 69 เท่า

    สาเหตุคือโน้ตบุ๊กหลับ (sleep) ระหว่างรัน เวลาที่นับเป็นเวลานาฬิกา
    จึงรวมเวลาที่เครื่องหลับเข้าไปด้วย พองานถูกปลุกขึ้นมาก็ถูกฆ่าทิ้งทันที
    ทั้งที่ CPU แทบไม่ได้ทำงานเลย

    หลักฐานคือครั้งที่สามงานเดียวกันเสร็จใน 393.7 วินาที CPU สบาย ๆ

    อันตรายคือระบบนับเป็นการลองหนึ่งครั้ง ถ้าเครื่องหลับสามคืนติดกัน
    งานที่ไม่มีปัญหาอะไรเลยจะถูกตีตราว่าล้มเหลวถาวร
    """
    from src.dock import MachineSuspended, describe_timeout

    with pytest.raises(MachineSuspended):
        describe_timeout(wall_seconds=62344.0, timeout=900.0)


def test_a_genuine_timeout_is_still_a_normal_failure():
    """
    งานที่ชนเพดานจริง ๆ ต้องนับเป็นความล้มเหลวเหมือนเดิม

    ถ้าเหมารวมว่าเครื่องหลับหมด โมเลกุลที่หนักจริงจะวนลองไม่จบ
    """
    from src.dock import MachineSuspended, VinaError, describe_timeout

    with pytest.raises(VinaError) as exc:
        describe_timeout(wall_seconds=905.0, timeout=900.0)
    assert not isinstance(exc.value, MachineSuspended)


def test_the_boundary_is_generous_to_slow_machines():
    """
    เครื่องช้าอาจเกินเพดานไปบ้าง ต้องไม่เหมาว่าหลับ
    ใช้เกณฑ์ที่ห่างจากเพดานมากพอจนอธิบายด้วยความช้าไม่ได้
    """
    from src.dock import MachineSuspended, describe_timeout

    with pytest.raises(MachineSuspended):
        describe_timeout(wall_seconds=12145.0, timeout=900.0)

    from src.dock import VinaError
    with pytest.raises(VinaError) as exc:
        describe_timeout(wall_seconds=1700.0, timeout=900.0)
    assert not isinstance(exc.value, MachineSuspended)
