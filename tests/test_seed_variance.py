# -*- coding: utf-8 -*-
"""
ชุดทดสอบ src/seed_variance.py — ความสม่ำเสมอเมื่อเปลี่ยน random seed

ข้อเสนอ 6.3 ข้อ 8 กำหนด

    ทำการจำลองซ้ำโดยกำหนดจำนวน seed ไว้ที่ 5 ค่า และเพิ่มได้ไม่เกิน 10 ค่า
    เฉพาะกับโมเลกุลที่ได้รับการคัดเลือกจากแต่ละวิธีเปรียบเทียบ
    โดยใช้โมเลกุล 20 อันดับแรก

🔴 "จำลองซ้ำ" คือ dock ใหม่ด้วย seed อื่น ไม่ใช่คำนวณจากผลเดิม
"""

from __future__ import annotations

import pytest

from src.errors import SetupError


# ===========================================================================
# 1. จำนวน seed ต้องอยู่ในขอบที่ประกาศไว้
# ===========================================================================

def test_seed_list_starts_from_the_docking_seed():
    """
    seed แรกต้องเป็น seed เดิมที่ dock ไปแล้ว ไม่งั้นต้อง dock ใหม่ทั้งหมด
    ทั้งที่มีผลอยู่แล้วหนึ่งชุด
    """
    from src.seed_variance import seeds_for

    assert seeds_for(42, 5) == [42, 43, 44, 45, 46]


def test_too_many_seeds_is_refused():
    """
    🔴 ข้อเสนอกำหนดขอบบนไว้ที่ 10 ค่า

    config เคยตั้งไว้ที่ 20 ซึ่งเกินเท่าตัว ถ้ารันตามนั้นจะกลายเป็น
    ทำเกินที่ลงทะเบียนไว้ล่วงหน้า ซึ่งเป็นสิ่งที่การประกาศขอบเขตมีไว้ป้องกัน
    """
    from src.seed_variance import MAX_SEEDS, seeds_for

    assert MAX_SEEDS == 10
    with pytest.raises(SetupError) as exc:
        seeds_for(42, 20)
    assert "10" in str(exc.value)


def test_too_few_seeds_is_refused():
    from src.seed_variance import seeds_for

    with pytest.raises(SetupError):
        seeds_for(42, 1)


def test_the_config_follows_the_proposal():
    """ค่าใน config ต้องไม่เกินขอบที่ข้อเสนอกำหนด"""
    from src.db import load_config
    from src.seed_variance import MAX_SEEDS, MIN_SEEDS

    n = int(load_config("config/config.yaml")["analysis"]["seed_variance_n_seeds"])
    assert MIN_SEEDS <= n <= MAX_SEEDS, (
        "config ตั้ง seed_variance_n_seeds = {} ซึ่งอยู่นอกช่วง {} ถึง {} "
        "ที่ข้อเสนอ 6.3 ข้อ 8 กำหนด".format(n, MIN_SEEDS, MAX_SEEDS))


# ===========================================================================
# 2. เลือกโมเลกุลให้ตรงกับที่ข้อเสนอกำหนด
# ===========================================================================

def _baselines(k=20):
    return {"selections": [
        {"method": "pareto", "k": k, "molecule_ids": [1, 2, 3]},
        {"method": "random", "k": k, "molecule_ids": [3, 4]},
        {"method": "weighted_sum", "k": k, "molecule_ids": [90, 91]},
        {"method": "pareto", "k": 10, "molecule_ids": [1]},
    ]}


def test_only_the_methods_the_proposal_named_are_included():
    """
    🔴 weighted_sum ไม่ได้อยู่ในข้อเสนอ เราเพิ่มเข้ามาเอง

    ถ้ารวมเข้าไปด้วย จำนวนโมเลกุลที่ต้อง dock ซ้ำจะโตจาก 98 เป็น 130 ตัว
    คิดเป็นเวลาเครื่องที่เพิ่มขึ้นราว 8 CPU-hours โดยไม่มีข้อเสนอรองรับ
    """
    from src.seed_variance import molecules_for_variance

    got = molecules_for_variance(_baselines(), k=20)
    assert got == {1, 2, 3, 4}, "ต้องไม่มี 90, 91 ของ weighted_sum"


def test_only_the_requested_k_is_used():
    from src.seed_variance import molecules_for_variance

    assert molecules_for_variance(_baselines(), k=10) == {1}


def test_no_molecules_is_refused():
    from src.seed_variance import molecules_for_variance

    with pytest.raises(SetupError) as exc:
        molecules_for_variance({"selections": []}, k=20)
    assert "baselines" in str(exc.value)


# ===========================================================================
# 3. การสรุปผล
# ===========================================================================

def _scores():
    """affinity ของสามโมเลกุล ข้าม 4 seed"""
    return {
        10: {42: -11.0, 43: -11.1, 44: -10.9, 45: -11.0},
        11: {42: -9.0, 43: -9.0, 44: -9.0, 45: -9.0},     # นิ่งสนิท
        12: {42: -10.0, 43: -8.0, 44: -12.0, 45: -9.5},   # แกว่งมาก
    }


def test_spread_is_measured_per_molecule():
    from src.seed_variance import molecule_spread

    got = {m: molecule_spread(v) for m, v in _scores().items()}

    assert got[11].sd == pytest.approx(0.0)
    assert got[11].range == pytest.approx(0.0)
    assert got[12].range == pytest.approx(4.0)
    assert got[12].sd > got[10].sd


def test_a_molecule_missing_a_seed_is_reported_not_guessed():
    """
    🔴 ห้ามเติมค่าที่หายไปด้วยค่าเฉลี่ย

    โมเลกุลที่ dock ไม่สำเร็จบาง seed ต้องถูกรายงานว่าข้อมูลไม่ครบ
    การเติมค่าจะทำให้ดูเหมือนนิ่งกว่าความจริง ซึ่งเข้าข้างข้อสรุปของเรา
    """
    from src.seed_variance import molecule_spread

    partial = molecule_spread({42: -10.0, 43: -10.2})
    assert partial.n == 2


def test_ranking_stability_uses_spearman():
    """
    วัดว่าลำดับภายในกลุ่มที่เลือกมาเปลี่ยนไปแค่ไหนเมื่อเปลี่ยน seed

    ใช้ affinity ดิบ ไม่ใช่เปอร์เซ็นไทล์ เพราะเปอร์เซ็นไทล์ต้องใช้ชุดสาร
    อ้างอิงที่ dock ด้วย seed เดียวกัน ซึ่งจะเพิ่มงานอีกหลายพันงาน
    """
    from src.seed_variance import order_stability

    same = order_stability({10: {42: -11.0, 43: -11.0},
                            11: {42: -9.0, 43: -9.0},
                            12: {42: -10.0, 43: -10.0}}, base_seed=42)
    assert same[43] == pytest.approx(1.0)

    flipped = order_stability({10: {42: -11.0, 43: -9.0},
                               11: {42: -9.0, 43: -11.0},
                               12: {42: -10.0, 43: -10.0}}, base_seed=42)
    assert flipped[43] == pytest.approx(-1.0)


def test_cli_knows_the_step():
    from src.cli import STEPS

    assert any(name == "seed-variance" for name, _m, _d in STEPS)


# ===========================================================================
# 4. 🔴 ขอบเขตของ receptor และการปฏิเสธผลที่ยังไม่มีข้อมูล
# ===========================================================================

def test_braf_is_not_part_of_seed_variance():
    """
    🔴 B-RAF เป็นตัวชี้วัดเสริม ไม่ได้อยู่ในการจัดอันดับ

    ข้อเสนอ 6.3 ข้อ 8 ให้ตรวจความสม่ำเสมอของ "โมเลกุลที่ได้รับการคัดเลือก"
    ซึ่งคัดเลือกด้วย C-RAF กับ VEGFR2 เท่านั้น

    เคสจริง 5 ธ.ค. 2569: รอบแรกเข้าคิวไป 3 receptor เพราะ braf_1uwh
    ก็เป็นชุดที่ 1 เหมือนกัน ทำให้งานโตจาก ~820 เป็น 1,232 งาน
    คิดเป็นเวลาเครื่องที่เสียไปราว 13 CPU-hours กับตัวเลขที่ไม่ได้ใช้
    """
    from src.seed_variance import RANKING_TARGETS, receptors_for_variance

    config = {"receptors": {
        "craf_model": {"target": "CRAF", "set": 1, "center": [0, 0, 0]},
        "vegfr2_4asd": {"target": "VEGFR2", "set": 1, "center": [0, 0, 0]},
        "braf_1uwh": {"target": "BRAF", "set": 1, "center": [0, 0, 0]},
        "vegfr2_3wzd": {"target": "VEGFR2", "set": 2, "center": [0, 0, 0]},
    }}

    assert RANKING_TARGETS == frozenset({"CRAF", "VEGFR2"})
    assert receptors_for_variance(config) == ["craf_model", "vegfr2_4asd"]


def test_a_receptor_without_a_box_is_skipped():
    from src.seed_variance import receptors_for_variance

    config = {"receptors": {
        "craf_model": {"target": "CRAF", "set": 1, "center": None},
        "vegfr2_4asd": {"target": "VEGFR2", "set": 1, "center": [0, 0, 0]},
    }}
    assert receptors_for_variance(config) == ["vegfr2_4asd"]


def test_a_report_with_no_complete_molecule_is_refused():
    """
    🔴 "ครบทุก seed 0 จาก 98" ไม่ใช่ผล มันคือยังไม่ได้รัน

    เคสจริง: รายงานพิมพ์ตารางออกมาสวยงามพร้อมเขียนไฟล์ผล ทั้งที่ยังไม่มี
    คะแนนของ seed ไหนนอกจาก seed เดิมเลย ถ้าปล่อยไว้จะมีไฟล์ผลที่ดู
    เหมือนทำแล้วแต่ว่างเปล่า แล้วเอาไปอ้างในเล่มไม่ได้
    """
    from src.seed_variance import ReceptorVariance, guard_has_data

    with pytest.raises(SetupError) as exc:
        guard_has_data([ReceptorVariance(receptor="craf_model",
                                         n_molecules=98, n_complete=0)])
    assert "dock" in str(exc.value)


def test_a_report_with_some_complete_molecules_passes():
    from src.seed_variance import ReceptorVariance, guard_has_data

    guard_has_data([ReceptorVariance(receptor="craf_model",
                                     n_molecules=98, n_complete=12)])
