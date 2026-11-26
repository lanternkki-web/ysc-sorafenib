# -*- coding: utf-8 -*-
"""
ชุดทดสอบ src/dude.py

ตอนนี้ตอบคำถามที่ทั้งโครงงานตั้งอยู่บนนั้น: คะแนน docking บอกอะไรได้ไหม
ถ้าคำนวณตัวชี้วัดผิด เราจะสรุปว่า docking ใช้ได้ทั้งที่ใช้ไม่ได้ (หรือกลับกัน)
โดยไม่มีอะไรฟ้องเลย
"""

from __future__ import annotations

import math

import pytest

from src.dude import (
    DUDE_FOR_RECEPTOR,
    NO_DUDE_SET,
    bedroc,
    build_set,
    enrichment_factor,
    read_ism,
    roc_auc,
    to_rows,
    verdict,
)
from src.errors import SetupError


def perfect(n_act=50, n_dec=500):
    """actives ได้คะแนนดีที่สุดทั้งหมด (Vina: ยิ่งติดลบยิ่งดี)"""
    scores = [-12.0 - i * 0.01 for i in range(n_act)] \
           + [-7.0 + i * 0.001 for i in range(n_dec)]
    labels = [1] * n_act + [0] * n_dec
    return scores, labels


# ===========================================================================
# 🔴 ทิศของคะแนน Vina
# ===========================================================================

def test_more_negative_affinity_counts_as_better():
    """
    🔴 คะแนน Vina ยิ่งติดลบยิ่งจับแน่น ซึ่งตรงข้ามกับ "คะแนนสูง = ดี" ปกติ

    ถ้าลืมกลับเครื่องหมาย จะได้ AUC ประมาณ 1 ลบของจริง แล้วสรุปกลับทิศ
    ทั้งหมด — และตัวเลขจะยังดูสมเหตุสมผลทุกอย่าง
    """
    scores, labels = perfect()
    assert roc_auc(scores, labels) == pytest.approx(1.0)

    reversed_scores = [-s for s in scores]
    assert roc_auc(reversed_scores, labels) == pytest.approx(0.0)


def test_random_scores_give_auc_near_half():
    import random as _r
    rng = _r.Random(0)
    labels = [1] * 50 + [0] * 500
    scores = [rng.uniform(-12, -7) for _ in labels]
    assert 0.35 < roc_auc(scores, labels) < 0.65


def test_auc_handles_ties_with_midrank():
    """
    🔴 คะแนน Vina ปัดเหลือทศนิยม 1-2 ตำแหน่ง ค่าเสมอจึงเกิดบ่อยมาก

    ถ้าเสมอกันหมด AUC ต้องเป็น 0.5 พอดี ไม่ใช่ 0 หรือ 1
    ซึ่งจะเกิดถ้าตัดสินด้วยลำดับที่ข้อมูลเข้ามา
    """
    scores = [-9.0] * 10
    labels = [1] * 5 + [0] * 5
    assert roc_auc(scores, labels) == pytest.approx(0.5)


def test_auc_is_independent_of_input_order():
    scores, labels = perfect(20, 40)
    pairs = list(zip(scores, labels))
    a = roc_auc([s for s, _l in pairs], [l for _s, l in pairs])
    pairs.reverse()
    b = roc_auc([s for s, _l in pairs], [l for _s, l in pairs])
    assert a == pytest.approx(b)


def test_auc_without_both_classes_is_nan():
    assert math.isnan(roc_auc([-9.0, -8.0], [1, 1]))
    assert math.isnan(roc_auc([-9.0, -8.0], [0, 0]))


# ===========================================================================
# Enrichment factor
# ===========================================================================

def test_perfect_ranking_gives_maximum_ef():
    """EF สูงสุดที่เป็นไปได้คือ 1/Ra เมื่อ top X% เป็น actives ล้วน"""
    scores, labels = perfect(50, 500)
    ra = 50 / 550
    assert enrichment_factor(scores, labels, 0.01) == pytest.approx(1 / ra, rel=0.01)


def test_random_ranking_gives_ef_near_one():
    import random as _r
    rng = _r.Random(3)
    labels = [1] * 50 + [0] * 500
    scores = [rng.uniform(-12, -7) for _ in labels]
    assert 0.0 <= enrichment_factor(scores, labels, 0.05) < 3.0


def test_reversed_ranking_gives_ef_zero():
    scores, labels = perfect(50, 500)
    assert enrichment_factor([-s for s in scores], labels, 0.01) == 0.0


def test_ef_without_actives_is_nan():
    assert math.isnan(enrichment_factor([-9.0, -8.0], [0, 0], 0.5))


# ===========================================================================
# BEDROC
# ===========================================================================

def test_bedroc_is_one_for_perfect_ranking():
    scores, labels = perfect(50, 500)
    assert bedroc(scores, labels) == pytest.approx(1.0, abs=0.02)


def test_bedroc_near_ra_for_random_ranking():
    """
    การเรียงแบบสุ่มควรได้ BEDROC ใกล้สัดส่วนของ actives (Ra)
    ซึ่งเป็นสมบัติที่กำหนดไว้ในนิยามของ BEDROC
    """
    import random as _r
    rng = _r.Random(11)
    labels = [1] * 50 + [0] * 500
    scores = [rng.uniform(-12, -7) for _ in labels]
    ra = 50 / 550
    assert abs(bedroc(scores, labels) - ra) < 0.12


def test_bedroc_is_zero_for_reversed_ranking():
    scores, labels = perfect(50, 500)
    assert bedroc([-s for s in scores], labels) == pytest.approx(0.0, abs=0.02)


# ===========================================================================
# 🔴 เป้าหมายที่ตรวจสอบไม่ได้ ต้องบอกตรง ๆ
# ===========================================================================

def test_craf_has_no_dude_set():
    """
    🔴 DUD-E ไม่มีชุดข้อมูลของ RAF1 — ต้องรายงานเป็นข้อจำกัด
    ห้ามเอา braf มาสวมแทนเงียบ ๆ เพราะเป็นคนละโปรตีน
    """
    assert "craf_model" in NO_DUDE_SET
    assert "craf_model" not in DUDE_FOR_RECEPTOR
    assert "RAF1" in NO_DUDE_SET["craf_model"]


def test_craf_set_build_is_refused_with_a_clear_reason(tmp_path):
    with pytest.raises(SetupError, match="RAF1"):
        build_set("craf_model", tmp_path, 10, 10, seed=1)


def test_unknown_receptor_is_refused(tmp_path):
    with pytest.raises(SetupError, match="DUD-E"):
        build_set("ไม่มี receptor นี้", tmp_path, 10, 10, seed=1)


def test_vegfr2_and_braf_are_mapped():
    assert DUDE_FOR_RECEPTOR["vegfr2_4asd"] == "vgfr2"
    assert DUDE_FOR_RECEPTOR["vegfr2_3wzd"] == "vgfr2"
    assert DUDE_FOR_RECEPTOR["braf_1uwh"] == "braf"


# ===========================================================================
# การอ่านไฟล์
# ===========================================================================

def test_reads_ism_format(tmp_path):
    p = tmp_path / "a.ism"
    p.write_text("CCO ZINC001 CHEMBL1\nCCC ZINC002\n", encoding="utf-8")
    assert read_ism(p) == [("CCO", "ZINC001"), ("CCC", "ZINC002")]


def test_blank_lines_are_skipped(tmp_path):
    p = tmp_path / "a.ism"
    p.write_text("CCO ZINC001\n\n   \nCCC ZINC002\n", encoding="utf-8")
    assert len(read_ism(p)) == 2


def test_html_error_page_is_detected(tmp_path, monkeypatch):
    """
    🔴 DUD-E ตอบ HTTP 200 พร้อมหน้า HTML เมื่อหาไฟล์ไม่เจอ

    ถ้าไม่ตรวจ เราจะเก็บหน้า error ไว้เป็นข้อมูล แล้วได้ชุดว่างเปล่า
    โดยไม่มีข้อความผิดพลาดอะไรเลย
    """
    import urllib.request

    from src.dude import download

    class FakeResponse:
        def read(self):
            return b"<!DOCTYPE html>\n<html><body>not found</body></html>"
        def __enter__(self):
            return self
        def __exit__(self, *a):
            return False

    monkeypatch.setattr(urllib.request, "urlopen",
                        lambda *a, **k: FakeResponse())
    with pytest.raises(SetupError, match="หน้าเว็บ"):
        download("vgfr2", "actives_final.ism", tmp_path)


# ===========================================================================
# การสุ่มต้องทำซ้ำได้
# ===========================================================================

def test_rows_are_labelled_correctly():
    from src.dude import DudeSet

    d = DudeSet(receptor="vegfr2_4asd", dude_target="vgfr2",
                actives=[("CCO", "A1")], decoys=[("CCC", "D1"), ("CC", "D2")])
    rows = to_rows(d)
    assert [r["label"] for r in rows] == [1, 0, 0]
    assert rows[0]["ligand_id"].startswith("DUDE_A_")
    assert rows[1]["ligand_id"].startswith("DUDE_D_")


def test_ligand_ids_do_not_collide_with_other_sets():
    """
    ชื่อต้องไม่ชนกับไลบรารี (SOR), สารอ้างอิง (CHEMBL) หรือชุดตรวจ (VAL_)
    ไม่งั้นไฟล์ pdbqt จะถูกเขียนทับและคะแนนจะปนกัน
    """
    from src.dude import DudeSet

    rows = to_rows(DudeSet("vegfr2_4asd", "vgfr2",
                           actives=[("CCO", "X")], decoys=[("CC", "Y")]))
    for r in rows:
        assert r["ligand_id"].startswith("DUDE_")


# ===========================================================================
# การแปลผล
# ===========================================================================

def test_verdict_flags_reversed_ranking():
    assert "กลับทิศ" in verdict(0.3)


def test_verdict_flags_near_random():
    assert "เดาสุ่ม" in verdict(0.55)


def test_verdict_accepts_good_separation():
    assert "✅" in verdict(0.75)
    assert "✅" in verdict(0.9)


def test_verdict_handles_nan():
    assert "คำนวณไม่ได้" in verdict(float("nan"))


def test_cli_knows_the_dude_step():
    from src.cli import STEPS
    assert "dude" in {name for name, _m, _d in STEPS}
