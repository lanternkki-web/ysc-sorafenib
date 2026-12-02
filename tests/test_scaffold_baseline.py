# -*- coding: utf-8 -*-
"""
ชุดทดสอบ src/scaffold_baseline.py — การคุมโครงสร้างแกนมีผลจริงแค่ไหน

ที่มา — แผนปรับงาน 30 พ.ย. 2569
---------------------------------------------------------------------------
อาจารย์เสนอให้เทียบกับ VAE ซึ่งไม่ควรทำ เพราะโมเดล generative แบบนั้น
ต้องการข้อมูลฝึกระดับแสนถึงล้านโมเลกุล ขณะที่เรามี 3,322 ตัวจากแกนเดียว
การเทียบจะไม่ยุติธรรมทั้งสองฝ่าย

baseline ที่ถูกและแฟร์กว่าคือ **สุ่มแทนที่ชิ้นส่วนจากคลัง CReM เดียวกัน
โดยไม่คุมตำแหน่งหรือไม่คงแกน** แล้วเทียบว่าได้โมเลกุลที่ผ่านเกณฑ์กี่เปอร์เซ็นต์

🔴 ข้อนี้ตอบคำถามที่อยู่ในชื่อโครงงานเราเอง
---------------------------------------------------------------------------
ชื่อโครงงานคือ "การสร้างโมเลกุลจากโครงสร้างแกน" (scaffold-based generation)
แต่ยังไม่มีการทดลองไหนพิสูจน์ว่าการคุมแกนมีผลจริงแค่ไหน
ข้อนี้แยกผลของการคุมแกนออกมาเป็นตัวเลข

ใช้คลังชิ้นส่วนเดียวกัน พารามิเตอร์เดียวกัน ต่างกันข้อเดียวคือคุมแกนหรือไม่
จึงเป็นการทดลองที่มีตัวแปรต้นตัวเดียว
"""

from __future__ import annotations

import copy
from pathlib import Path

import pytest

from src.scaffold_baseline import (
    compare_libraries,
    has_scaffold,
    scaffold_retention,
)

SORAFENIB = ("CNC(=O)c1cc(Oc2ccc(NC(=O)Nc3ccc(Cl)c(C(F)(F)F)c3)cc2)ccn1")


# ===========================================================================
# 1. ตรวจว่าแกนยังอยู่ไหม
# ===========================================================================

def test_sorafenib_itself_has_the_scaffold(base_config):
    """ซอราเฟนิบต้องมีแกน diaryl urea อยู่แล้วตามนิยาม"""
    assert has_scaffold(SORAFENIB, base_config)


def test_a_molecule_with_the_urea_broken_does_not_have_the_scaffold(base_config):
    """
    เปลี่ยนยูเรียเป็นเอไมด์ = แกนหายไป

    นี่คือสิ่งที่เกิดขึ้นได้เมื่อปล่อยให้ CReM แทนที่ได้ทุกตำแหน่ง
    """
    amide = "CNC(=O)c1cc(Oc2ccc(NC(=O)c3ccc(Cl)c(C(F)(F)F)c3)cc2)ccn1"
    assert not has_scaffold(amide, base_config)


def test_unreadable_smiles_counts_as_no_scaffold(base_config):
    """SMILES ที่อ่านไม่ได้ต้องไม่ทำให้ทั้งคำสั่งพัง"""
    assert not has_scaffold("ไม่ใช่ SMILES", base_config)
    assert not has_scaffold("", base_config)


def test_scaffold_retention_is_a_fraction(base_config):
    broken = "CNC(=O)c1cc(Oc2ccc(NC(=O)c3ccc(Cl)c(C(F)(F)F)c3)cc2)ccn1"
    kept, total = scaffold_retention([SORAFENIB, SORAFENIB, broken], base_config)
    assert (kept, total) == (2, 3)


def test_scaffold_retention_of_nothing_is_zero_not_a_crash(base_config):
    assert scaffold_retention([], base_config) == (0, 0)


# ===========================================================================
# 2. เทียบสองไลบรารี
# ===========================================================================

def test_constrained_library_keeps_the_scaffold_in_every_molecule(base_config):
    """
    ไลบรารีที่คุมแกนต้องคงแกนไว้ 100% ตามนิยาม

    ถ้าไม่ใช่ แปลว่าการคุมแกนในขั้นสร้างโมเลกุลมีบั๊ก ซึ่งกระทบทั้งโครงงาน
    """
    rep = compare_libraries(
        constrained=[SORAFENIB, SORAFENIB],
        unconstrained=[SORAFENIB,
                       "CNC(=O)c1cc(Oc2ccc(NC(=O)c3ccc(Cl)c(C(F)(F)F)c3)cc2)ccn1"],
        config=base_config)

    assert rep.constrained.scaffold_kept == 2
    assert rep.constrained.scaffold_fraction == pytest.approx(1.0)
    assert rep.unconstrained.scaffold_kept == 1
    assert rep.unconstrained.scaffold_fraction == pytest.approx(0.5)


def test_report_states_the_difference_in_scaffold_retention(base_config):
    """ตัวเลขที่ต้องขึ้นสไลด์คือผลต่างของสองฝั่ง"""
    rep = compare_libraries(
        constrained=[SORAFENIB] * 4,
        unconstrained=[SORAFENIB] + ["CCO"] * 3,
        config=base_config)
    assert rep.retention_gap == pytest.approx(0.75)


def test_summary_mentions_both_sides_and_the_gap(base_config):
    rep = compare_libraries(constrained=[SORAFENIB],
                            unconstrained=["CCO"], config=base_config)
    text = rep.summary()
    assert "คุมแกน" in text and "ไม่คุมแกน" in text
    assert "100.0%" in text and "0.0%" in text


def test_comparing_nothing_is_refused(base_config):
    """
    ไม่มีโมเลกุลให้เทียบ ต้องบอกว่าต้องรันอะไรก่อน ไม่ใช่คืนศูนย์เฉย ๆ

    ศูนย์เปอร์เซ็นต์กับ "ยังไม่ได้สร้าง" เป็นคนละเรื่องกันสิ้นเชิง
    """
    from src.errors import SetupError
    with pytest.raises(SetupError):
        compare_libraries(constrained=[], unconstrained=[], config=base_config)


# ===========================================================================
# 3. การสร้างแบบไม่คุมแกน
# ===========================================================================

def test_unconstrained_generation_passes_no_replace_ids(base_config, monkeypatch):
    """
    🔴 โหมดไม่คุมแกนต้องไม่ส่ง replace_ids ให้ CReM

    replace_ids คือรายการอะตอมที่อนุญาตให้แทนที่ การส่งค่าไปคือการคุมแกน
    ถ้าเผลอส่งไปด้วย การทดลองจะกลายเป็นเทียบของเหมือนกันสองฝั่ง
    แล้วได้ข้อสรุปว่า "การคุมแกนไม่มีผล" ซึ่งผิดและตรวจจับยากมาก
    """
    import src.scaffold_baseline as mod

    seen: dict = {}

    def fake_mutate(parent, **kw):
        seen.update(kw)
        return [SORAFENIB]

    monkeypatch.setattr(mod, "_mutate_mol", lambda: fake_mutate)

    cfg = copy.deepcopy(base_config)
    cfg["generation"]["crem_db"] = __file__          # ให้ผ่านการตรวจว่ามีไฟล์
    mod.generate_unconstrained(cfg, max_replacements=5)

    assert "replace_ids" not in seen or seen["replace_ids"] is None, \
        "โหมดไม่คุมแกนต้องไม่จำกัดตำแหน่งที่แทนที่ได้"
    assert seen.get("radius") == cfg["generation"]["radius"], "พารามิเตอร์อื่นต้องเหมือนกัน"
    assert seen.get("max_inc") == cfg["generation"]["max_inc"]


def test_missing_crem_database_says_so_clearly(base_config):
    """ฐานข้อมูลชิ้นส่วนไม่ได้อยู่ใน repo ต้องบอกให้ชัดว่าหาไม่เจอ"""
    from src.errors import SetupError
    import src.scaffold_baseline as mod

    cfg = copy.deepcopy(base_config)
    cfg["generation"]["crem_db"] = "ไม่มีไฟล์นี้.db"
    with pytest.raises(SetupError) as exc:
        mod.generate_unconstrained(cfg)
    assert "ไม่มีไฟล์นี้.db" in str(exc.value)


def test_cli_knows_the_step():
    from src.cli import STEPS
    assert "scaffold-baseline" in {name for name, _m, _d in STEPS}


# ===========================================================================
# 4. ฐานข้อมูลชิ้นส่วนอยู่คนละที่ในแต่ละเครื่อง
# ===========================================================================

def test_crem_db_path_can_be_given_on_the_command_line():
    """
    🔴 ต้องชี้ path ของฐานข้อมูล CReM ได้จากบรรทัดคำสั่ง

    เคสจริง 1 ธ.ค. 2569: ไฟล์อยู่ที่ C:\\YSC-sorafenib\\crem_db\\... ซึ่งอยู่
    นอกโฟลเดอร์โปรเจกต์หนึ่งชั้น ส่วน config ระบุ path แบบสัมพัทธ์
    จึงไปหาใน C:\\YSC-sorafenib\\ysc-pipeline\\crem_db\\... แล้วไม่เจอ

    ห้ามแก้ config.yaml เพื่อเรื่องนี้ เพราะ config hash จะเปลี่ยน
    แล้วไม่ตรงกับอีกเครื่อง ซึ่งเป็นค่าที่ใช้ยืนยันว่าสองเครื่องใช้
    พารามิเตอร์ชุดเดียวกัน ไฟล์นี้อยู่นอก repo และอยู่คนละที่ในแต่ละเครื่อง
    จึงไม่ควรอยู่ในสิ่งที่ถูก hash ตั้งแต่แรก
    """
    import argparse

    import src.scaffold_baseline as mod

    ap = argparse.ArgumentParser()
    # สร้าง parser แบบเดียวกับใน main เพื่อตรวจว่ามีตัวเลือกนี้
    src = Path(mod.__file__).read_text(encoding="utf-8")
    assert "--crem-db" in src, "ต้องมีตัวเลือก --crem-db ในบรรทัดคำสั่ง"


def test_missing_database_suggests_nearby_copies(tmp_path, base_config):
    """
    หาไม่เจอ ต้องช่วยหาให้ ไม่ใช่บอกแค่ว่าไม่เจอ

    ผู้ใช้ต้องรันคำสั่งค้นหาเองสองรอบกว่าจะเจอว่าไฟล์อยู่ชั้นบน
    ถ้าโปรแกรมมองหาที่ใกล้ ๆ ให้ด้วยก็จบในครั้งเดียว
    """
    import copy

    from src.errors import SetupError
    import src.scaffold_baseline as mod

    # วางไฟล์ไว้ "ชั้นบน" ของที่ config ชี้
    (tmp_path / "crem_db").mkdir()
    real = tmp_path / "crem_db" / "chembl33_sa2_f5.db"
    real.write_bytes(b"x")

    work = tmp_path / "ysc-pipeline"
    work.mkdir()

    cfg = copy.deepcopy(base_config)
    cfg["generation"]["crem_db"] = str(work / "crem_db" / "chembl33_sa2_f5.db")

    with pytest.raises(SetupError) as exc:
        mod.generate_unconstrained(cfg)

    msg = str(exc.value)
    assert str(real) in msg, "ต้องบอกว่าเจอไฟล์ที่ไหน\n" + msg
    assert "--crem-db" in msg, "ต้องบอกวิธีใช้ path นั้น"


def test_an_explicit_path_is_used_as_given(base_config, monkeypatch, tmp_path):
    """path ที่ให้มาทางบรรทัดคำสั่งต้องถูกใช้ตรง ๆ ไม่ใช่ของใน config"""
    import copy

    import src.scaffold_baseline as mod

    seen: dict = {}
    monkeypatch.setattr(mod, "_mutate_mol",
                        lambda: lambda parent, **kw: seen.update(kw) or [SORAFENIB])

    given = tmp_path / "ที่อื่น.db"
    given.write_bytes(b"x")

    cfg = copy.deepcopy(base_config)
    cfg["generation"]["crem_db"] = "ไม่มีไฟล์นี้.db"
    mod.generate_unconstrained(cfg, crem_db=given, max_replacements=3)

    assert seen["db_name"] == str(given)


# ===========================================================================
# 5. บอกตรง ๆ ว่าคอลัมน์ไหนเทียบกันไม่ได้
# ===========================================================================

def test_report_warns_that_the_filter_column_is_circular_when_prefiltered(base_config):
    """
    🔴 ต้องกำกับว่าคอลัมน์ตัวกรองเทียบกันไม่ได้ เมื่อฝั่งคุมแกนโหลดจาก
       ไลบรารีที่ถูกกรองมาแล้ว

    เคสจริง 1 ธ.ค. 2569: ผลที่ได้คือ

        คุมแกน (วิธีเรา)   100.0% ยังมีแกน   100.0% ผ่านตัวกรองเคมี
        ไม่คุมแกน           82.0% ยังมีแกน    89.0% ผ่านตัวกรองเคมี

    ตัวเลข 100% ของคอลัมน์ขวาไม่ใช่ผล แต่เป็นการวนกลับไปหาตัวเอง เพราะ
    library_filtered.csv คือไลบรารีที่ผ่านตัวกรองมาแล้ว ตามตาราง funnel
    ที่ตัดออก 0 ตัวทุกชั้น

    ถ้าไม่กำกับไว้ จะกลายเป็นการอ้างว่า "การคุมแกนทำให้ผ่านตัวกรอง 100%"
    ซึ่งไม่จริง และกรรมการสายสถิติจับได้ทันที

    ส่วนคอลัมน์ "ยังมีแกน" เทียบกันได้ เพราะนั่นคือสิ่งที่กำลังวัด
    """
    from src.scaffold_baseline import compare_libraries

    rep = compare_libraries(constrained=[SORAFENIB], unconstrained=[SORAFENIB],
                            config=base_config, constrained_prefiltered=True)
    text = rep.summary()
    assert "เทียบกันไม่ได้" in text or "วนกลับ" in text, text
    assert rep.constrained_prefiltered is True


def test_no_warning_when_both_sides_are_freshly_generated(base_config):
    """สร้างใหม่ทั้งสองฝั่ง คอลัมน์ตัวกรองเทียบกันได้ ไม่ต้องเตือน"""
    from src.scaffold_baseline import compare_libraries

    rep = compare_libraries(constrained=[SORAFENIB], unconstrained=[SORAFENIB],
                            config=base_config, constrained_prefiltered=False)
    assert "เทียบกันไม่ได้" not in rep.summary()


def test_scaffold_column_is_always_comparable(base_config):
    """
    คอลัมน์การคงแกนต้องรายงานผลต่างเสมอ ไม่ว่าจะกรองมาก่อนหรือไม่

    เพราะการคงแกนคือสิ่งที่การทดลองนี้วัด และฝั่งคุมแกนได้ 100%
    เพราะ CReM ถูกสั่งห้ามแตะแกน ซึ่งเป็นผลของการออกแบบที่ตั้งใจ
    """
    from src.scaffold_baseline import compare_libraries

    rep = compare_libraries(constrained=[SORAFENIB], unconstrained=["CCO"],
                            config=base_config, constrained_prefiltered=True)
    assert rep.retention_gap == pytest.approx(1.0)
    assert "ผลต่างของการคงแกน" in rep.summary()
