# -*- coding: utf-8 -*-
"""
ชุดทดสอบ src/novelty.py — อนุพันธ์ที่สร้างขึ้นเป็นของใหม่จริงหรือไม่

ที่มา — แผนปรับงาน 30 พ.ย. 2569
---------------------------------------------------------------------------
หนึ่งใน baseline ที่แผนเสนอคือ "เทียบความใหม่กับอนุพันธ์ซอราเฟนิบที่มีใน
ChEMBL ... ใช้ตอบว่าโมเลกุลที่ได้ไม่ใช่ของเก่าที่คนรู้จักแล้ว"

คำถามที่ต้องตอบคือ กรรมการถามว่า "โมเลกุลที่หามาได้ มีคนทำไว้แล้วหรือเปล่า"
ถ้าตอบไม่ได้ ผลทั้งหมดก็ไม่มีน้ำหนัก

ข้อนี้ไม่ต้องใช้ฐานข้อมูลชิ้นส่วนของ CReM จึงรันได้ทุกเครื่อง ต่างจาก
scaffold-baseline ที่ต้องมีไฟล์ขนาดหลายร้อย MB

🔴 ต้องเทียบด้วย InChIKey ที่ปรับมาตรฐานแล้วเท่านั้น
---------------------------------------------------------------------------
SMILES เดียวกันเขียนได้หลายแบบ การเทียบด้วยข้อความตรง ๆ จะบอกว่า
"ไม่ซ้ำ" ทั้งที่เป็นโมเลกุลเดียวกัน ทำให้รายงานความใหม่สูงเกินจริง
"""

from __future__ import annotations

import pytest

from src.novelty import (
    NoveltyReport,
    exact_overlap,
    nearest_similarity,
    novelty_bands,
)

# ซอราเฟนิบ และตัวที่ต่างกันแค่หมู่เมทิล
SORAFENIB = "CNC(=O)c1cc(Oc2ccc(NC(=O)Nc3ccc(Cl)c(C(F)(F)F)c3)cc2)ccn1"
NEAR = "CCNC(=O)c1cc(Oc2ccc(NC(=O)Nc3ccc(Cl)c(C(F)(F)F)c3)cc2)ccn1"
FAR = "CCO"


# ===========================================================================
# 1. ซ้ำแบบตรงตัว
# ===========================================================================

def test_exact_overlap_counts_molecules_already_known():
    lib = ["AAAAAAAAAAAAAA-X-N", "BBBBBBBBBBBBBB-X-N", "CCCCCCCCCCCCCC-X-N"]
    known = {"BBBBBBBBBBBBBB-X-N", "ZZZZZZZZZZZZZZ-X-N"}
    hits, total = exact_overlap(lib, known)
    assert (hits, total) == (1, 3)


def test_exact_overlap_ignores_duplicates_inside_the_library():
    """โมเลกุลเดียวกันนับครั้งเดียว ไม่งั้นสัดส่วนจะเพี้ยน"""
    lib = ["AAAAAAAAAAAAAA-X-N", "AAAAAAAAAAAAAA-X-N"]
    hits, total = exact_overlap(lib, {"AAAAAAAAAAAAAA-X-N"})
    assert (hits, total) == (1, 1)


def test_exact_overlap_of_an_empty_library_is_not_a_crash():
    assert exact_overlap([], {"AAAAAAAAAAAAAA-X-N"}) == (0, 0)


# ===========================================================================
# 2. ความคล้ายกับตัวที่ใกล้ที่สุด
# ===========================================================================

def test_nearest_similarity_is_one_for_a_molecule_that_is_already_known(base_config):
    """โมเลกุลที่มีอยู่แล้วต้องได้ค่าความคล้าย 1.0 พอดี"""
    sims = nearest_similarity([SORAFENIB], [SORAFENIB, FAR], base_config)
    assert sims[0] == pytest.approx(1.0)


def test_a_close_analogue_scores_high_but_below_one(base_config):
    """อนุพันธ์ที่ต่างกันแค่หมู่เล็ก ๆ ต้องคล้ายมากแต่ไม่ใช่ตัวเดียวกัน"""
    sims = nearest_similarity([NEAR], [SORAFENIB], base_config)
    assert 0.5 < sims[0] < 1.0


def test_an_unrelated_molecule_scores_low(base_config):
    sims = nearest_similarity([FAR], [SORAFENIB], base_config)
    assert sims[0] < 0.3


def test_nearest_similarity_without_anything_known_is_zero(base_config):
    """
    ไม่มีสารอ้างอิงให้เทียบ ต้องคืนศูนย์ ไม่ใช่ระเบิด

    ศูนย์ในที่นี้แปลว่า "ไม่มีอะไรใกล้เคียงเลย" ซึ่งตีความได้ตรงตัว
    """
    assert nearest_similarity([SORAFENIB], [], base_config) == [0.0]


def test_unreadable_smiles_does_not_stop_the_whole_run(base_config):
    sims = nearest_similarity([SORAFENIB, "ไม่ใช่ SMILES"], [SORAFENIB], base_config)
    assert len(sims) == 2
    assert sims[0] == pytest.approx(1.0)
    assert sims[1] == 0.0


# ===========================================================================
# 3. แบ่งระดับความใหม่
# ===========================================================================

def test_novelty_bands_split_at_the_thresholds_from_config(base_config):
    """
    ใช้เกณฑ์เดียวกับที่ข้อเสนอกำหนดไว้สำหรับ Tanimoto
    คล้ายน้อย < 0.4 · ปานกลาง 0.4-0.6 · คล้ายมาก >= 0.6
    """
    bands = novelty_bands([0.1, 0.45, 0.72, 0.95, 0.6], base_config)
    assert bands["คล้ายน้อย"] == 1
    assert bands["คล้ายปานกลาง"] == 1
    assert bands["คล้ายมาก"] == 3


def test_bands_of_nothing_are_all_zero(base_config):
    assert set(novelty_bands([], base_config).values()) == {0}


# ===========================================================================
# 4. รายงาน
# ===========================================================================

def test_report_says_how_many_are_already_known():
    rep = NoveltyReport(n_library=3322, n_known=10407, n_exact=0,
                        bands={"คล้ายน้อย": 10, "คล้ายปานกลาง": 300, "คล้ายมาก": 3012},
                        max_similarity=0.98, median_similarity=0.71)
    text = rep.summary()
    assert "3,322" in text and "10,407" in text
    assert "0" in text


def test_report_flags_when_many_are_already_known():
    """
    ถ้าซ้ำเยอะ ต้องเตือนให้ชัด ไม่ใช่รายงานตัวเลขเฉย ๆ

    การที่โมเลกุลส่วนใหญ่มีคนทำไว้แล้ว เป็นข้อค้นพบที่ต้องพูดบนเวที
    ไม่ใช่ตัวเลขที่ซ่อนไว้ในตาราง
    """
    rep = NoveltyReport(n_library=100, n_known=5000, n_exact=40,
                        bands={}, max_similarity=1.0, median_similarity=0.9)
    assert "🔴" in rep.summary()


def test_cli_knows_the_step():
    from src.cli import STEPS
    assert "novelty" in {name for name, _m, _d in STEPS}
