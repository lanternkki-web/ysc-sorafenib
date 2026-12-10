# -*- coding: utf-8 -*-
"""
ชุดทดสอบ src/consistency.py — สมมติฐาน 3.2

สิ่งที่เทสต์เหล่านี้ตั้งใจจับ คือความผิดพลาดที่ทำให้ "การเปรียบเทียบ"
ให้คำตอบที่ดูสมเหตุสมผลแต่ผิด ซึ่งอันตรายกว่าโค้ดที่พังตรง ๆ
"""

from __future__ import annotations

import numpy as np
import pytest

from src.consistency import (
    METHODS,
    STRUCTURE_BLIND,
    Pool,
    consistency_table,
    paired_index_delta,
    select_indices,
)
from src.errors import SetupError


def make_pool(n: int = 400, seed: int = 0) -> Pool:
    """
    กลุ่มผู้สมัครปลอม โดยให้ VEGFR2 ของสองโครงสร้างสัมพันธ์กันบางส่วน
    เหมือนข้อมูลจริงที่ 4ASD กับ 3WZD ให้ผลต่างกันพอสมควร
    """
    rng = np.random.default_rng(seed)
    craf = rng.uniform(0, 100, n)
    v_a = rng.uniform(0, 100, n)
    v_b = 0.5 * v_a + 0.5 * rng.uniform(0, 100, n)
    return Pool(
        ids=np.arange(n),
        craf=craf,
        vegfr2_a=v_a,
        vegfr2_b=v_b,
        tanimoto=rng.uniform(0, 1, n),
        sora_craf=50.0,
        sora_vegfr2=50.0,
    )


# ===========================================================================
# 1. การเลือกต้องยุติธรรม
# ===========================================================================

@pytest.mark.parametrize("method", METHODS)
def test_every_method_picks_exactly_k(method):
    pool = make_pool()
    picked = select_indices(method, pool, pool.vegfr2_a, k=20,
                            rng=np.random.default_rng(1))
    assert len(set(picked)) == len(picked), "เลือกซ้ำ"
    if method == "constraint_only":
        assert len(picked) == min(20, int(pool.passes(pool.vegfr2_a).sum()))
    else:
        assert len(picked) == 20


@pytest.mark.parametrize("method", METHODS)
def test_every_method_picks_from_the_pool(method):
    pool = make_pool()
    picked = select_indices(method, pool, pool.vegfr2_a, k=20,
                            rng=np.random.default_rng(1))
    assert set(picked) <= set(range(len(pool)))


# ===========================================================================
# 2. 🔴 วิธีที่ไม่ได้ใช้ VEGFR2 ต้องถูกทำเครื่องหมายไว้
# ===========================================================================

@pytest.mark.parametrize("method", sorted(STRUCTURE_BLIND))
def test_structure_blind_methods_are_identical_across_structures(method):
    """
    🔴 นี่คือเหตุผลที่ตัววัดนี้ใช้ตัดสินเดี่ยว ๆ ไม่ได้

    tanimoto ดูแค่ความคล้ายโครงสร้างกับซอราเฟนิบ craf_only ดูแค่ C-RAF
    ทั้งคู่ไม่ได้ใช้ VEGFR2 เลย พอเปลี่ยนโครงสร้าง VEGFR2 อันดับจึงไม่ขยับ
    และได้คะแนนเต็มโดยอัตโนมัติ ไม่ใช่เพราะเสถียร แต่เพราะหูหนวก

    เทสต์นี้ตรึงข้อเท็จจริงนั้นไว้ เพื่อให้ไม่มีใครอ่านคะแนนเต็มเป็นชัยชนะ
    """
    pool = make_pool()
    a = select_indices(method, pool, pool.vegfr2_a, k=20,
                       rng=np.random.default_rng(1))
    b = select_indices(method, pool, pool.vegfr2_b, k=20,
                       rng=np.random.default_rng(1))
    assert set(a) == set(b)


def test_the_table_marks_structure_blind_methods():
    pool = make_pool()
    rows = consistency_table(pool, k_values=[20], seed=1)
    blind = {r.method: r for r in rows if r.method in STRUCTURE_BLIND}
    assert blind, "ไม่มีวิธีที่ไม่ใช้ VEGFR2 ในตารางเลย"
    for r in blind.values():
        assert r.structure_blind is True
        assert r.index == pytest.approx(1.0), "ควรได้เต็มโดยอัตโนมัติ"
    for r in rows:
        if r.method not in STRUCTURE_BLIND:
            assert r.structure_blind is False


def test_our_method_actually_uses_the_second_structure():
    """ถ้าวิธีเราไม่ขยับเลยเมื่อเปลี่ยนโครงสร้าง แปลว่าต่อสายผิด"""
    pool = make_pool()
    a = select_indices("pareto", pool, pool.vegfr2_a, k=20,
                       rng=np.random.default_rng(1))
    b = select_indices("pareto", pool, pool.vegfr2_b, k=20,
                       rng=np.random.default_rng(1))
    assert set(a) != set(b)


# ===========================================================================
# 3. ช่วงความเชื่อมั่นของผลต่าง
# ===========================================================================

def test_paired_delta_uses_the_same_resample_for_both_methods(monkeypatch):
    """
    🔴 ต้องสุ่มชุดเดียวกันให้ทั้งสองวิธี

    ถ้าสุ่มคนละชุด ความผันผวนของการสุ่มจะไม่หักล้างกัน ช่วงที่ได้จะกว้างเกินจริง
    แล้วจะสรุปว่า "ไม่ต่าง" ทั้งที่ต่างจริง
    """
    from src import consistency

    pool = make_pool()
    seen: list[bytes] = []
    real = consistency.Pool.subset

    def spy(self, idx):
        seen.append(np.asarray(idx).tobytes())
        return real(self, idx)

    monkeypatch.setattr(consistency.Pool, "subset", spy)
    paired_index_delta(pool, "pareto", "rspi_only", k=20, rounds=5, seed=3)

    assert len(seen) == 5, (
        "สร้างกลุ่มย่อย {} ครั้งจาก 5 รอบ — ถ้ามากกว่ารอบ แปลว่าแต่ละวิธี"
        "ได้กลุ่มของตัวเอง ซึ่งไม่ใช่การจับคู่".format(len(seen)))


def test_a_method_compared_with_itself_has_zero_difference():
    pool = make_pool()
    iv = paired_index_delta(pool, "pareto", "pareto", k=20, rounds=20, seed=3)
    assert iv.value == pytest.approx(0.0, abs=1e-12)
    assert iv.lo == pytest.approx(0.0, abs=1e-12)
    assert iv.hi == pytest.approx(0.0, abs=1e-12)


def test_k_bigger_than_the_pool_is_refused():
    pool = make_pool(n=30)
    with pytest.raises(SetupError):
        consistency_table(pool, k_values=[30], seed=1)


# ===========================================================================
# 4. 🔴 ช่วงความเชื่อมั่นต้องครอบค่ากลางของตัวเองเสมอ
# ===========================================================================

def test_the_bootstrap_keeps_the_pool_the_same_size():
    """
    🔴 ต้นเหตุจริงของช่วงที่ผิด — ขนาดกลุ่มเปลี่ยนระหว่าง bootstrap

    เคสจริง 2 ธ.ค. 2569: 5 จาก 15 คู่ได้ช่วงที่ไม่ครอบค่ากลางของตัวเอง

        random K=50   ค่ากลาง +0.162   ช่วง [+0.205, +0.389]

    ตอนแรกสุ่มแบบคืนที่แล้ว "ตัดตัวซ้ำออก" แต่ละรอบจึงเหลือกลุ่มประมาณ
    63% ของเดิม และดัชนี Kuncheva ขึ้นกับขนาดกลุ่มโดยตรง
    แต่ละรอบจึงประมาณค่าคนละตัวกับค่าที่รายงาน การกระจายเลยเลื่อนทั้งก้อน

    ตอนแรกฉันแก้ด้วยช่วงแบบ basic แล้วเทสต์จับได้ว่ายังไม่ครอบค่ากลางอยู่ดี
    เพราะมันแก้ความเอนเอียง ไม่ได้แก้เรื่องที่ประมาณค่าคนละตัว

    วิธีที่ถูกคือสุ่มแบบคืนที่โดยเก็บตัวซ้ำไว้ ซึ่งเป็น bootstrap มาตรฐาน
    ขนาดกลุ่มจึงเท่าเดิมทุกรอบ และประมาณค่าตัวเดียวกับที่รายงาน
    """
    from src import consistency

    pool = make_pool(n=200)
    sizes: list[int] = []
    real = consistency.Pool.subset

    def spy(self, idx):
        sizes.append(len(np.asarray(idx)))
        return real(self, idx)

    import pytest as _pytest
    mp = _pytest.MonkeyPatch()
    mp.setattr(consistency.Pool, "subset", spy)
    try:
        paired_index_delta(pool, "pareto", "rspi_only", k=20, rounds=6, seed=3)
    finally:
        mp.undo()

    assert sizes, "ไม่ได้สร้างกลุ่มย่อยเลย"
    assert set(sizes) == {len(pool)}, (
        "ขนาดกลุ่มเปลี่ยนระหว่าง bootstrap: {}".format(sorted(set(sizes))))


@pytest.mark.parametrize("other", ["random", "tanimoto", "rspi_only",
                                   "constraint_only"])
def test_the_interval_always_contains_its_own_point_estimate(other):
    """
    🔴 ถ้าช่วงไม่ครอบค่ากลาง แปลว่าช่วงนั้นไม่ได้อธิบายค่าที่รายงาน

    เคสจริง 2 ธ.ค. 2569: 5 จาก 15 คู่มีค่ากลางอยู่นอกช่วงของตัวเอง เช่น
        random K=50   ค่ากลาง +0.162   ช่วง [+0.205, +0.389]
    แล้วสรุปว่า "ต่างกันอย่างมีนัยสำคัญ" ทั้งที่ช่วงคำนวณผิด

    สาเหตุ: การสุ่มแบบคืนที่แล้วตัดตัวซ้ำทำให้แต่ละรอบเหลือกลุ่มเล็กลง
    ประมาณ 63% ของเดิม และดัชนี Kuncheva ขึ้นกับขนาดกลุ่มโดยตรง
    การกระจายของ bootstrap จึงเลื่อนไปทั้งก้อนเทียบกับค่าที่คำนวณจากกลุ่มเต็ม

    แก้ด้วยช่วงแบบ basic (reverse percentile) ซึ่งออกแบบมาสำหรับกรณีนี้
    """
    pool = make_pool()
    iv = paired_index_delta(pool, "pareto", other, k=20, rounds=120, seed=5)
    assert iv.lo <= iv.value <= iv.hi, (
        "ค่ากลาง {:+.4f} อยู่นอกช่วง [{:+.4f}, {:+.4f}]"
        .format(iv.value, iv.lo, iv.hi))


def test_our_selection_matches_the_pipeline_ranking():
    """
    🔴 "วิธีของเรา" ในไฟล์นี้ ต้องเป็นวิธีเดียวกับที่ไปป์ไลน์ใช้จริง

    ลำดับสุดท้ายถูกเขียนไว้สองที่ คือ select_top_k ใน rank.py
    กับการเรียงใน rank_results.build_ranking ถ้าสองที่นี้ไม่ตรงกัน
    ตัวเลขในไฟล์นี้จะเป็นของวิธีที่ไม่มีใครใช้จริง และไม่มีอะไรฟ้อง

    ตรวจกับข้อมูลจริงแล้วตรงกัน 10/10 และ 20/20 เมื่อ 2 ธ.ค. 2569
    เทสต์นี้กันไม่ให้สองที่นั้นแยกจากกันในอนาคต
    """
    from src.rank import rank_molecules, rspi_variant, select_top_k

    sort_key = rspi_variant()[1]

    pool = make_pool(n=300, seed=7)
    mols = rank_molecules(list(pool.craf), list(pool.vegfr2_a),
                          pool.sora_craf, pool.sora_vegfr2)

    # ลำดับแบบเดียวกับที่ rank_results ใช้เรียงตารางอันดับ
    order = sorted(
        range(len(mols)),
        key=lambda i: (mols[i].front_rank == 0, mols[i].front_rank,
                       -mols[i].crowding,
                       *sort_key(mols[i].percentile_craf,
                                 mols[i].percentile_vegfr2)))

    for k in (10, 20, 50):
        from_pipeline = order[:k]
        from_here = select_indices("pareto", pool, pool.vegfr2_a, k,
                                   np.random.default_rng(1))
        assert from_pipeline == from_here, "K={} ลำดับไม่ตรงกัน".format(k)
        assert select_top_k(mols, k) == from_here


def test_the_report_shouts_when_an_interval_misses_its_point():
    """ตาข่ายรอง — ถ้าหลุดอีกต้องขึ้นตัวแดง ไม่ใช่รายงานเงียบ ๆ"""
    from src.consistency import ConsistencyReport, Delta

    rep = ConsistencyReport(k_values=[20], n_pool=100)
    rep.deltas = [Delta(k=20, other="random", value=0.162, lo=0.205, hi=0.389)]
    text = rep.summary()

    assert "ไม่ครอบค่ากลาง" in text
    assert "เชื่อไม่ได้" in text


def test_the_report_separates_fair_comparisons_from_blind_ones():
    """
    🔴 ตัวเลขรวมอ่านผิดได้ ถ้าไม่แยกวิธีที่ได้คะแนนเต็มมาฟรี

    คู่ที่แพ้ทั้งหมดเป็นวิธีที่ไม่ใช้ VEGFR2 เลย ถ้ารายงานแค่ "ชนะ 5 จาก 15"
    จะอ่านเหมือนวิธีเราแพ้สองในสาม ทั้งที่แพ้เฉพาะคู่ที่เทียบไม่ได้ตั้งแต่ต้น
    """
    from src.consistency import ConsistencyReport, Delta

    rep = ConsistencyReport(k_values=[20], n_pool=1000)
    rep.deltas = [
        Delta(k=20, other="random", value=0.2, lo=0.1, hi=0.3),
        Delta(k=20, other="rspi_only", value=0.1, lo=-0.1, hi=0.3),
        Delta(k=20, other="tanimoto", value=-0.8, lo=-0.9, hi=-0.7),
    ]
    text = rep.summary()

    assert "เทียบเฉพาะวิธีที่ใช้คะแนน VEGFR2 จริง (2 คู่)" in text
    assert "ชนะ 1 · เสมอ 1 · แพ้ 0" in text


# ===========================================================================
# 5. ผลที่ตัดสินด้วยเส้นแบ่งพอดี ต้องเตือน
# ===========================================================================

def test_a_bound_sitting_on_zero_is_flagged():
    """
    🔴 ดัชนี Kuncheva เป็นค่าไม่ต่อเนื่อง ขอบล่างจึงตกที่ศูนย์พอดีบ่อยมาก

    เคสจริง 2 ธ.ค. 2569: 5 จาก 9 คู่ที่เทียบกันได้ มีขอบล่างอยู่ที่
    +0.0000 พอดี ผลคือการรันด้วย 200 รอบได้ "ชนะ 5" ส่วน 1,000 รอบ
    ได้ "ชนะ 4" ทั้งที่ข้อมูลชุดเดียวกัน ต่างกันแค่จำนวนรอบ

    การเขียนในเล่มว่า "ชนะอย่างมีนัยสำคัญ 4 คู่" จึงเปราะมาก
    ถ้ามีคนรันซ้ำแล้วได้ 5 จะดูเหมือนเราทำข้อมูลไม่ซ้ำ

    สิ่งที่มั่นคงกว่าคือ ค่ากลางเป็นบวกทั้งเก้าคู่ และไม่แพ้สักคู่
    """
    from src.consistency import ConsistencyReport, Delta

    rep = ConsistencyReport(k_values=[10], n_pool=1000)
    rep.deltas = [
        Delta(k=10, other="random", value=0.201, lo=0.00004, hi=0.401),
        # คู่นี้ตอนนี้ขึ้นว่า "ไม่ต่าง" แต่ขอบชิดศูนย์เท่ากัน จึงพลิกได้เหมือนกัน
        Delta(k=10, other="constraint_only", value=0.15, lo=-0.00002, hi=0.30),
        Delta(k=10, other="rspi_only", value=0.151, lo=0.0503, hi=0.302),
    ]
    text = rep.summary()

    assert "ติดขอบ" in text, "ไม่ได้เตือนเรื่องผลที่ตัดสินด้วยเส้นแบ่งพอดี"
    assert "2 คู่" in text, "ต้องนับทั้งฝั่งที่ชนะและฝั่งที่เสมอ"


def test_no_warning_when_nothing_sits_on_the_boundary():
    from src.consistency import ConsistencyReport, Delta

    rep = ConsistencyReport(k_values=[10], n_pool=1000)
    rep.deltas = [Delta(k=10, other="random", value=0.2, lo=0.09, hi=0.31)]
    assert "ติดขอบ" not in rep.summary()
