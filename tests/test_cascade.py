# -*- coding: utf-8 -*-
"""
ชุดทดสอบ src/cascade.py — กลยุทธ์เลือกโมเลกุลมา dock (ข้อ 7)

ข้อ 7 ตอบคำถามหลักของโครงงาน
---------------------------------------------------------------------------
"ถ้าเลือกโมเลกุลมา dock อย่างฉลาด จะเจอตัวที่ดีได้ครบพอ ๆ กับ dock ทุกตัว
 โดยใช้เวลาน้อยกว่ามากไหม"

การจะตอบได้ต้องเทียบหลายกลยุทธ์บนเงื่อนไขเดียวกัน และ random เป็นเส้นฐาน
ที่ขาดไม่ได้ เพราะถ้ากลยุทธ์ฉลาดไม่ชนะการสุ่ม ก็ไม่มีอะไรให้เล่า

🔴 เลือกกลยุทธ์ไว้ล่วงหน้าแล้ว ห้ามเพิ่มหรือตัดหลังเห็นกราฟ
---------------------------------------------------------------------------
config.yaml กำกับไว้เองว่าเกณฑ์ที่ประกาศล่วงหน้าห้ามแก้หลังเห็นผล
การเพิ่มกลยุทธ์ที่หกเพราะห้าตัวแรกแพ้ random คือการเลือกคำตอบที่อยากได้
"""

from __future__ import annotations

import copy

import numpy as np
import pytest

from src.cascade import (
    STRATEGY_NAMES,
    Candidates,
    pick_batch,
    SimulationResult,
    compare_to_baseline,
    recall_at_k,
    simulate_strategy,
)

# โมเลกุลสามตัวแรกเป็นญาติกันหมด (เบนซีนติดหมู่อัลคิลยาวขึ้นเรื่อย ๆ)
# ตัวที่สี่เป็นคนละโครงเลย ใช้ทดสอบว่ากลยุทธ์ที่อ้างว่ากระจายทำได้จริงไหม
NEAR_DUPLICATES = ["c1ccccc1C", "c1ccccc1CC", "c1ccccc1CCC"]
DISTINCT = "C1CCNCC1O"


def _candidates(ids, predicted, sigma, smiles=None) -> Candidates:
    return Candidates(
        ids=list(ids),
        predicted=np.asarray(predicted, dtype=float),
        sigma=np.asarray(sigma, dtype=float),
        smiles=list(smiles) if smiles else None,
    )


# ===========================================================================
# 1. สัญญาที่ทุกกลยุทธ์ต้องทำตามเหมือนกัน
# ===========================================================================

@pytest.mark.parametrize("strategy", STRATEGY_NAMES)
def test_every_strategy_returns_exactly_the_batch_size(strategy, base_config):
    """
    ทุกกลยุทธ์ต้องคืนจำนวนที่ขอเป๊ะ และต้องเป็นโมเลกุลที่อยู่ในชุดผู้สมัครเท่านั้น

    ถ้ากลยุทธ์ใดคืนเกินหรือขาด งบที่แต่ละกลยุทธ์ใช้จะไม่เท่ากัน
    แล้วกราฟ budget-vs-recall จะเทียบกันไม่ได้เลย ซึ่งทำให้ทั้งการทดลองเสีย
    """
    ids = list(range(20))
    rng = np.random.default_rng(0)
    cand = _candidates(
        ids, rng.normal(-8, 1, 20), rng.uniform(0.1, 1.0, 20),
        smiles=[NEAR_DUPLICATES[i % 3] for i in range(20)])

    picked = pick_batch(strategy, cand, n=5, config=base_config, seed=42)

    assert len(picked) == 5
    assert len(set(picked)) == 5, "ห้ามเลือกตัวเดิมซ้ำในรอบเดียว"
    assert set(picked) <= set(ids), "ห้ามเลือกโมเลกุลนอกชุดผู้สมัคร"


@pytest.mark.parametrize("strategy", STRATEGY_NAMES)
def test_every_strategy_is_reproducible(strategy, base_config):
    """seed เดียวกันต้องได้ชุดเดิม ไม่งั้นการทดลองซ้ำไม่ได้"""
    ids = list(range(20))
    rng = np.random.default_rng(1)
    cand = _candidates(
        ids, rng.normal(-8, 1, 20), rng.uniform(0.1, 1.0, 20),
        smiles=[NEAR_DUPLICATES[i % 3] for i in range(20)])

    first = pick_batch(strategy, cand, n=5, config=base_config, seed=7)
    second = pick_batch(strategy, cand, n=5, config=base_config, seed=7)
    assert first == second


@pytest.mark.parametrize("strategy", STRATEGY_NAMES)
def test_every_strategy_handles_batch_larger_than_pool(strategy, base_config):
    """ขอมากกว่าที่เหลือ ต้องคืนเท่าที่มี ไม่ใช่พังตอนรอบสุดท้ายของการทดลอง"""
    ids = [1, 2, 3]
    cand = _candidates(ids, [-9.0, -8.0, -7.0], [0.2, 0.5, 0.1],
                       smiles=NEAR_DUPLICATES)
    picked = pick_batch(strategy, cand, n=10, config=base_config, seed=0)
    assert sorted(picked) == [1, 2, 3]


# ===========================================================================
# 2. พฤติกรรมเฉพาะตัวของแต่ละกลยุทธ์
# ===========================================================================

def test_greedy_takes_the_best_predicted(base_config):
    """greedy = เอาค่าทำนายที่ดีที่สุด (ติดลบมากที่สุด) ล้วน ๆ"""
    cand = _candidates([10, 11, 12, 13],
                       predicted=[-7.0, -9.5, -8.0, -9.9],
                       sigma=[0.1, 0.1, 0.1, 0.1])
    assert sorted(pick_batch("greedy", cand, n=2, config=base_config, seed=0)) == [11, 13]


def test_uncertainty_takes_the_least_certain(base_config):
    """uncertainty = เอาตัวที่โมเดลเห็นไม่ตรงกันมากที่สุด ไม่สนค่าทำนาย"""
    cand = _candidates([10, 11, 12, 13],
                       predicted=[-9.9, -9.8, -7.0, -7.1],
                       sigma=[0.1, 0.2, 2.0, 1.5])
    assert sorted(pick_batch("uncertainty", cand, n=2, config=base_config, seed=0)) == [12, 13]


def test_ucb_prefers_an_uncertain_molecule_over_a_slightly_better_sure_one(base_config):
    """
    UCB ต่างจาก greedy ตรงที่ยอมเสี่ยงกับตัวที่ยังไม่แน่ใจ

    โมเลกุล 12 ทำนายได้แย่กว่า 11 เล็กน้อย แต่ความไม่แน่นอนสูงกว่ามาก
    แปลว่ามันอาจดีกว่าที่คิดก็ได้ ถ้า UCB ไม่เลือกตัวนี้ แสดงว่ามันทำตัว
    เหมือน greedy ทุกประการ แล้วการมีสองกลยุทธ์ก็ไม่มีความหมาย
    """
    cand = _candidates([10, 11, 12],
                       predicted=[-7.0, -9.0, -8.5],
                       sigma=[0.1, 0.1, 2.0])

    greedy = pick_batch("greedy", cand, n=1, config=base_config, seed=0)
    ucb = pick_batch("ucb", cand, n=1, config=base_config, seed=0)

    assert greedy == [11]
    assert ucb == [12]


def test_greedy_diverse_avoids_picking_near_duplicates(base_config):
    """
    greedy_diverse ต้องไม่หยิบญาติสนิทมาทั้งคู่ ทั้งที่ค่าทำนายดีที่สุดสองอันดับแรก

    เหตุผลที่กลยุทธ์นี้มีอยู่: ถ้า dock อนุพันธ์ที่แทบเหมือนกันสามตัว
    เราจะได้ข้อมูลใหม่น้อยมากเมื่อเทียบกับเวลาเครื่องที่เสียไป
    และโมเดลรอบถัดไปก็จะไม่ได้เรียนรู้อะไรเพิ่ม

    ถ้าข้อนี้พัง กลยุทธ์นี้ก็เป็นแค่ greedy ที่ช้ากว่า
    """
    cand = _candidates(
        [10, 11, 12],
        predicted=[-9.9, -9.8, -9.0],     # สองอันดับแรกเป็นญาติกัน
        sigma=[0.2, 0.2, 0.2],
        smiles=[NEAR_DUPLICATES[0], NEAR_DUPLICATES[1], DISTINCT],
    )

    greedy = sorted(pick_batch("greedy", cand, n=2, config=base_config, seed=0))
    diverse = sorted(pick_batch("greedy_diverse", cand, n=2, config=base_config, seed=0))

    assert greedy == [10, 11], "greedy ควรหยิบสองอันดับแรกซึ่งเป็นญาติกัน"
    assert 12 in diverse, "greedy_diverse ต้องหยิบตัวที่ต่างโครงเข้ามาด้วย"


def test_random_ignores_predictions_entirely(base_config):
    """
    random ต้องไม่สนค่าทำนายเลย — มันคือเส้นฐานที่ใช้ตัดสินว่ากลยุทธ์อื่นดีจริงไหม

    ถ้า random เผลอมองค่าทำนาย เส้นฐานจะสูงเกินจริง แล้วกลยุทธ์ที่ฉลาด
    จะดูเหมือนไม่ช่วยอะไร ทั้งที่จริงช่วย
    """
    ids = list(range(40))
    good = _candidates(ids, predicted=np.linspace(-12, -6, 40),
                       sigma=np.full(40, 0.3))
    reversed_pred = _candidates(ids, predicted=np.linspace(-6, -12, 40),
                                sigma=np.full(40, 0.3))

    a = pick_batch("random", good, n=10, config=base_config, seed=5)
    b = pick_batch("random", reversed_pred, n=10, config=base_config, seed=5)
    assert a == b, "กลับค่าทำนายแล้วผลต้องไม่เปลี่ยน แปลว่าไม่ได้ใช้ค่าทำนาย"


def test_random_baseline_is_in_the_strategy_list():
    """ถ้าไม่มีเส้นฐาน จะไม่มีอะไรบอกว่ากลยุทธ์อื่นดีกว่าการสุ่มจริงไหม"""
    assert "random" in STRATEGY_NAMES
    assert len(STRATEGY_NAMES) == 5


# ===========================================================================
# 3. การวัดผล — recall@K
# ===========================================================================

def test_recall_at_k_counts_how_many_of_the_true_best_were_found():
    """
    recall@K = ในบรรดา K ตัวที่ดีที่สุดจริง ๆ เราหาเจอแล้วกี่เปอร์เซ็นต์

    นี่คือตัวเลขที่ตอบคำถามของโครงงานโดยตรง ไม่ใช่ความแม่นของโมเดล
    โมเดลจะทำนายคลาดเคลื่อนแค่ไหนไม่สำคัญ ถ้ามันพาเราไปเจอตัวที่ดีได้ครบ
    """
    true_scores = {1: -11.0, 2: -10.0, 3: -9.0, 4: -8.0, 5: -7.0}

    assert recall_at_k([1, 2], true_scores, k=2) == pytest.approx(1.0)
    assert recall_at_k([1, 5], true_scores, k=2) == pytest.approx(0.5)
    assert recall_at_k([4, 5], true_scores, k=2) == pytest.approx(0.0)
    assert recall_at_k([1, 2, 3], true_scores, k=3) == pytest.approx(1.0)


def test_recall_at_k_ignores_molecules_outside_the_scored_set():
    """โมเลกุลที่ยังไม่มีคะแนนจริงต้องไม่ถูกนับว่า 'หาเจอแล้ว'"""
    true_scores = {1: -11.0, 2: -10.0, 3: -9.0}
    assert recall_at_k([1, 99], true_scores, k=2) == pytest.approx(0.5)


def test_recall_at_k_rejects_k_larger_than_the_scored_set():
    """ขอ K มากกว่าจำนวนที่มีคะแนนจริง = คำถามที่ตอบไม่ได้ ต้องบอกให้ชัด"""
    with pytest.raises(ValueError, match="K"):
        recall_at_k([1], {1: -9.0, 2: -8.0}, k=5)


# ===========================================================================
# 4. การจำลอง budget-vs-recall
#
# 🔴 สังเกตว่าไม่มีเทสต์ไหนยืนยันว่า "กลยุทธ์ฉลาดต้องชนะ random"
#    เพราะนั่นคือคำถามของการทดลอง ไม่ใช่สิ่งที่โค้ดรับประกันได้
#    เทสต์ที่ยืนยันผลการทดลองล่วงหน้า = เขียนคำตอบไว้ก่อนแล้วไปหาหลักฐาน
#    (โครงงานนี้เคยพลาดแบบนั้นมาแล้วกับ test_more_processes_finish_faster
#     ซึ่งยืนยันว่า "ขนานต้องเร็วกว่าเสมอ" แล้วพังบน Windows)
# ===========================================================================

def _toy_problem(n_scored: int = 40):
    """
    สร้างปัญหาจำลองที่เรียนรู้ได้จริง: คะแนนขึ้นกับน้ำหนักโมเลกุล

    ใช้ของจริงทั้งหมด (RDKit, RandomForest) ไม่ใช่ของปลอม เพราะเทสต์ที่
    ผ่านด้วยโมเดลปลอมไม่ได้บอกอะไรเลยว่าโค้ดเส้นทางจริงทำงานไหม
    """
    from rdkit import Chem
    from rdkit.Chem import Descriptors

    cores = ["c1ccccc1", "c1ccncc1", "C1CCCCC1", "c1ccc2ccccc2c1", "C1CCNCC1"]
    subs = ["C", "CC", "CCC", "O", "OC", "N", "NC", "F"]
    smiles_by_id, true_affinity = {}, {}
    mid = 1
    for core in cores:
        for sub in subs:
            if mid > n_scored:
                break
            smi = core + sub
            smiles_by_id[mid] = smi
            mw = Descriptors.MolWt(Chem.MolFromSmiles(smi))
            true_affinity[mid] = -7.0 - 0.01 * mw
            mid += 1
    return smiles_by_id, true_affinity


def _fast_config(base_config):
    """ลดจำนวนต้นไม้ลงเพื่อให้เทสต์เร็ว โดยยังเดินเส้นทางโค้ดจริงทุกบรรทัด"""
    cfg = copy.deepcopy(base_config)
    cfg["surrogate"]["hyperparams"]["n_estimators"] = 20
    cfg["active_learning"]["batch_size"] = 5
    cfg["active_learning"]["n_rounds"] = 3
    return cfg


def test_simulation_records_one_point_per_round(base_config):
    """
    ต้องได้จุดบนกราฟหนึ่งจุดต่อหนึ่งรอบ บวกจุดเริ่มต้นจาก seed set

    งบประมาณต้องเพิ่มทีละ batch_size เป๊ะ ไม่งั้นแกน x ของกราฟเทียบกันไม่ได้
    """
    cfg = _fast_config(base_config)
    smiles_by_id, true_affinity = _toy_problem()
    seed_ids = sorted(true_affinity)[:10]

    result = simulate_strategy(
        strategy="greedy", pool_ids=sorted(true_affinity), true_affinity=true_affinity,
        seed_ids=seed_ids, smiles_by_id=smiles_by_id, config=cfg, k=5, seed=42)

    assert result.strategy == "greedy"
    assert result.budgets == [10, 15, 20, 25]
    assert len(result.recall) == len(result.budgets)


@pytest.mark.parametrize("strategy", STRATEGY_NAMES)
def test_recall_never_decreases_as_budget_grows(strategy, base_config):
    """
    ยิ่ง dock มาก recall ต้องไม่ลดลง — เป็นคุณสมบัติทางคณิตศาสตร์ของ recall

    ถ้าข้อนี้พัง แปลว่าการนับ "หาเจอแล้ว" ผิด เช่นลืมสะสมของรอบก่อน
    ซึ่งจะทำให้กราฟทั้งใบผิดโดยที่ยังดูเหมือนกราฟปกติ
    """
    cfg = _fast_config(base_config)
    smiles_by_id, true_affinity = _toy_problem()
    seed_ids = sorted(true_affinity)[:10]

    result = simulate_strategy(
        strategy=strategy, pool_ids=sorted(true_affinity), true_affinity=true_affinity,
        seed_ids=seed_ids, smiles_by_id=smiles_by_id, config=cfg, k=5, seed=42)

    assert result.recall == sorted(result.recall)


def test_simulation_is_deterministic(base_config):
    """seed เดียวกันต้องได้กราฟเดิม ไม่งั้นผลการทดลองซ้ำไม่ได้"""
    cfg = _fast_config(base_config)
    smiles_by_id, true_affinity = _toy_problem()
    seed_ids = sorted(true_affinity)[:10]

    kwargs = dict(strategy="ucb", pool_ids=sorted(true_affinity),
                  true_affinity=true_affinity, smiles_by_id=smiles_by_id,
                  seed_ids=seed_ids, config=cfg, k=5, seed=42)
    first = simulate_strategy(**kwargs)
    second = simulate_strategy(**kwargs)

    assert first.budgets == second.budgets
    assert first.recall == second.recall


def test_simulation_stops_when_the_pool_runs_out(base_config):
    """
    ขอหลายรอบกว่าที่โมเลกุลจะพอ ต้องหยุดเองอย่างเรียบร้อย

    รอบสุดท้ายของการทดลองจริงจะเจอสถานการณ์นี้เสมอ ถ้าพังตรงนี้
    จะเสียผลทั้งการทดลองตอนที่ใกล้จะเสร็จที่สุด
    """
    cfg = _fast_config(base_config)
    cfg["active_learning"]["n_rounds"] = 50
    smiles_by_id, true_affinity = _toy_problem(n_scored=20)
    seed_ids = sorted(true_affinity)[:10]

    result = simulate_strategy(
        strategy="greedy", pool_ids=sorted(true_affinity), true_affinity=true_affinity,
        seed_ids=seed_ids, smiles_by_id=smiles_by_id, config=cfg, k=5, seed=42)

    assert result.budgets[-1] == 20, "ต้องหยุดเมื่อ dock ครบทุกตัวแล้ว"
    assert result.recall[-1] == pytest.approx(1.0), "dock ครบแล้ว recall ต้องเป็น 1"


def test_random_baseline_never_trains_a_model(base_config, monkeypatch):
    """
    เส้นฐาน random ต้องไม่แตะโมเดลเลย

    ถ้ามันเผลอใช้ค่าทำนาย เส้นฐานจะสูงเกินจริง แล้วกลยุทธ์อื่นจะดูเหมือน
    ไม่ช่วยอะไร ทั้งที่ช่วย ซึ่งทำให้ข้อสรุปของโครงงานผิดไปคนละทาง

    ทดสอบด้วยการทำให้การเทรนพังทันทีที่ถูกเรียก ถ้า random ยังทำงานได้
    แปลว่ามันไม่ได้เรียกจริง
    """
    import src.cascade as cascade

    def explode(*args, **kwargs):
        raise AssertionError("เส้นฐาน random ต้องไม่เทรนโมเดล")

    monkeypatch.setattr(cascade, "_fit_predict", explode)

    cfg = _fast_config(base_config)
    smiles_by_id, true_affinity = _toy_problem()
    seed_ids = sorted(true_affinity)[:10]

    result = simulate_strategy(
        strategy="random", pool_ids=sorted(true_affinity), true_affinity=true_affinity,
        seed_ids=seed_ids, smiles_by_id=smiles_by_id, config=cfg, k=5, seed=42)

    assert len(result.budgets) == 4


# ===========================================================================
# 5. การเทียบกับเส้นฐาน — ต้องไม่ยุบเหลือตัวเลขเดียว
# ===========================================================================

def _result(strategy, budgets, recall):
    return SimulationResult(strategy=strategy, k=10,
                            budgets=list(budgets), recall=list(recall))


def test_comparison_reports_every_budget_not_just_the_last():
    """
    ต้องเทียบทุกงบ ไม่ใช่เฉพาะงบสุดท้าย

    ถ้าจำนวนรอบมากพอจน dock ครบทุกตัว งบสุดท้ายจะเป็นจุดที่ทุกกลยุทธ์
    ได้ recall 100% เท่ากันหมดโดยอัตโนมัติ การสรุปที่จุดนั้นจึงบอกว่า
    "ทุกกลยุทธ์เท่ากัน" เสมอ ทั้งที่ระหว่างทางอาจต่างกันมหาศาล

    นี่คือกับดักที่ทำให้สรุปผลการทดลองผิดทั้งที่ข้อมูลถูกต้อง
    """
    results = [
        _result("random", [10, 20, 30], [0.2, 0.5, 1.0]),
        _result("greedy", [10, 20, 30], [0.2, 1.0, 1.0]),
    ]

    diff = compare_to_baseline(results, baseline="random")

    assert "greedy" in diff
    assert len(diff["greedy"]) == 3, "ต้องได้ส่วนต่างครบทุกงบ"
    assert diff["greedy"] == pytest.approx([0.0, 0.5, 0.0])


def test_comparison_excludes_the_baseline_itself():
    """เส้นฐานไม่ต้องเทียบกับตัวเอง"""
    results = [
        _result("random", [10, 20], [0.2, 0.5]),
        _result("greedy", [10, 20], [0.2, 1.0]),
    ]
    assert "random" not in compare_to_baseline(results, baseline="random")


def test_comparison_without_a_baseline_is_refused():
    """
    ไม่มีเส้นฐานแล้วเทียบไม่ได้ ต้องบอกให้ชัดแทนการคืนค่าว่าง ๆ

    ตัวเลข recall ลอย ๆ ที่ไม่มีเส้นฐานตีความไม่ได้ ถ้าเงียบ ๆ คืนผลว่าง
    คนอ่านอาจคิดว่า "ไม่มีความแตกต่าง" ซึ่งคนละความหมายกับ "เทียบไม่ได้"
    """
    results = [_result("greedy", [10, 20], [0.2, 1.0])]
    with pytest.raises(ValueError, match="random"):
        compare_to_baseline(results, baseline="random")


def test_comparison_refuses_curves_measured_at_different_budgets():
    """
    งบไม่ตรงกันแล้วลบกันตรง ๆ ไม่ได้ — ต้องปฏิเสธ ไม่ใช่เทียบมั่ว

    ถ้ากลยุทธ์สองตัวใช้งบคนละชุด การลบ recall ทีละตำแหน่งคือการเทียบ
    คนละจุดบนแกน x ซึ่งให้ตัวเลขที่ดูสมเหตุสมผลแต่ไม่มีความหมาย
    """
    results = [
        _result("random", [10, 20, 30], [0.2, 0.5, 1.0]),
        _result("greedy", [10, 25], [0.2, 1.0]),
    ]
    with pytest.raises(ValueError, match="งบ"):
        compare_to_baseline(results, baseline="random")


# ===========================================================================
# 6. ต่อเข้ากับ CLI รวม
# ===========================================================================

def test_cli_knows_cascade_step():
    from src.cli import STEPS
    assert "cascade" in {name for name, _module, _desc in STEPS}


def test_cascade_module_can_be_run_from_the_cli():
    """
    ต้องมี main() จริง ไม่ใช่แค่มีชื่ออยู่ในสารบัญ

    เทสต์ที่เช็กแค่ว่าชื่ออยู่ใน STEPS ผ่านได้ทั้งที่คำสั่งรันไม่ได้เลย
    เพราะ cli.py import main แบบ lazy ตอน dispatch เท่านั้น
    """
    from src.cascade import main
    assert callable(main)
