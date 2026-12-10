# -*- coding: utf-8 -*-
"""
ชุดทดสอบ src/ensemble.py

ตรวจว่าการรวมคะแนนข้ามโครงสร้างทำตามสิ่งที่ประกาศไว้ใน
docs/แผน-ensemble-docking.md เป๊ะ — ถ้าคำนวณผิดทางใดทางหนึ่ง เราจะสรุปว่า
ensemble ช่วย (หรือไม่ช่วย) ผิดไปจากความจริง โดยไม่มีอะไรฟ้องเลย

ประเด็นที่ต้องกันไว้
- ทิศของคะแนน Vina (ยิ่งติดลบยิ่งดี) ทั้งใน MIN และ ECR
- ต้องเทียบบน "สารชุดเดียวกัน" เท่านั้น (ตัดตัวที่มีไม่ครบสองโครงสร้าง)
- bootstrap ต้องทำซ้ำได้เป๊ะด้วย seed เดิม
- เกณฑ์ตัดสินต้องครบทั้งสองข้อ (สูงกว่าทั้งสอง + CI ไม่คร่อมศูนย์)
"""

from __future__ import annotations

import json

import pytest

from src.ensemble import (
    DECISION_METRICS,
    PRIMARY_METRICS,
    ecr_default_sigma,
    ecr_pseudo_score,
    ecr_scores,
    ensemble_report,
    ensemble_vegfr2_affinities,
    main,
    metric_block,
    min_ensemble,
    paired_bootstrap_ci,
    ranking_stability,
    scores_by_ligand,
)
from src.dude import roc_auc
from src.errors import SetupError


# ===========================================================================
# วิธีรวมหลัก: MIN
# ===========================================================================

def test_min_ensemble_takes_best_affinity_per_molecule():
    """ยิ่งติดลบยิ่งดี -> ensemble ต้องหยิบค่าที่ต่ำกว่า (จับแน่นกว่า) ของแต่ละตัว"""
    a = [-8.0, -9.0, -6.0]
    b = [-9.5, -7.0, -6.5]
    assert min_ensemble([a, b]) == [-9.5, -9.0, -6.5]


def test_min_ensemble_rejects_unequal_lengths():
    """🔴 ต้องเป็นสารชุดเดียวกัน ถ้าความยาวต่างกันคือผิดชุด ต้องหยุด"""
    with pytest.raises(SetupError):
        min_ensemble([[-8.0, -9.0], [-9.0]])


# ===========================================================================
# วิธีเทียบ: ECR
# ===========================================================================

def test_ecr_pseudo_score_keeps_vina_direction():
    """
    🔴 ECR ให้ค่า "ยิ่งสูงยิ่งดี" ตรงข้ามกับ Vina ต้องกลับเครื่องหมายก่อนป้อน
    ตัวชี้วัด ถ้าลืม จะได้ AUC กลับทิศ

    โครงสร้างที่เรียง active ไว้หน้าสุดทั้งคู่ -> ECR ควรให้ AUC ~ 1.0
    """
    n_act, n_dec = 20, 180
    # actives คะแนนดี (ติดลบมาก), decoys คะแนนแย่ — เหมือนกันทั้งสองโครงสร้าง
    sa = [-12.0 - i * 0.01 for i in range(n_act)] + [-7.0 + i * 0.001 for i in range(n_dec)]
    sb = list(sa)
    labels = [1] * n_act + [0] * n_dec
    pseudo = ecr_pseudo_score([sa, sb], sigma=ecr_default_sigma(len(labels)))
    assert roc_auc(pseudo, labels) > 0.95


def test_ecr_reversed_labels_give_low_auc():
    """ถ้าเครื่องหมายผิดทิศจะได้ ~1−AUC — ตรวจว่า decoys อยู่หน้าให้ AUC ต่ำ"""
    n_act, n_dec = 20, 180
    sa = [-7.0 + i * 0.001 for i in range(n_act)] + [-12.0 - i * 0.01 for i in range(n_dec)]
    labels = [1] * n_act + [0] * n_dec
    pseudo = ecr_pseudo_score([sa, sa], sigma=ecr_default_sigma(len(labels)))
    assert roc_auc(pseudo, labels) < 0.05


def test_ecr_is_scale_invariant():
    """
    ECR รวมด้วย "อันดับ" จึงไม่ขึ้นกับสเกลคะแนน — ถ้าเลื่อน/ขยายคะแนนของ
    โครงสร้างหนึ่ง อันดับ ECR ต้องไม่เปลี่ยน (นี่คือเหตุผลที่เลือก ECR
    เพราะ 4ASD กับ 3WZD มีช่วงคะแนนไม่เท่ากัน)
    """
    import random
    rng = random.Random(3)
    a = [rng.uniform(-12, -6) for _ in range(50)]
    b = [rng.uniform(-11, -5) for _ in range(50)]
    base = ecr_scores([a, b], sigma=5.0)
    shifted = ecr_scores([[x * 3.0 - 4.0 for x in a], b], sigma=5.0)
    order_base = sorted(range(50), key=lambda i: -base[i])
    order_shift = sorted(range(50), key=lambda i: -shifted[i])
    assert order_base == order_shift


# ===========================================================================
# bootstrap จับคู่
# ===========================================================================

def _separated(n_act=30, n_dec=270, gap_ens=0.0, seed=0):
    """สร้างคะแนน: ensemble ดีกว่า single ตาม gap_ens"""
    import random
    rng = random.Random(seed)
    labels = [1] * n_act + [0] * n_dec
    single = [rng.uniform(-10, -8) if l else rng.uniform(-9, -7) for l in labels]
    ens = [s - (gap_ens if l else 0.0) for s, l in zip(single, labels)]
    return ens, single, labels


def test_bootstrap_is_reproducible_with_same_seed():
    """🔴 seed เดิมต้องได้ช่วงเดิมเป๊ะ ไม่งั้นผลตัดสินไม่สามารถทำซ้ำได้"""
    ens, single, labels = _separated(gap_ens=0.5, seed=1)
    r1 = paired_bootstrap_ci(ens, single, labels, "auc", rounds=500, seed=20261210)
    r2 = paired_bootstrap_ci(ens, single, labels, "auc", rounds=500, seed=20261210)
    assert r1["lo"] == r2["lo"] and r1["hi"] == r2["hi"] and r1["point"] == r2["point"]


def test_bootstrap_ci_contains_zero_when_methods_identical():
    """ensemble = single -> ผลต่างควรเป็น 0 และ CI ต้องคร่อมศูนย์"""
    ens, single, labels = _separated(gap_ens=0.0, seed=2)
    r = paired_bootstrap_ci(ens, ens, labels, "auc", rounds=500, seed=20261210)
    assert r["point"] == pytest.approx(0.0, abs=1e-9)
    assert not r["excludes_zero"]


def test_bootstrap_ci_excludes_zero_when_clearly_better():
    """ensemble ดีกว่าชัดเจน -> CI ต้องไม่คร่อมศูนย์และอยู่ฝั่งบวก"""
    ens, single, labels = _separated(gap_ens=3.0, seed=3)
    r = paired_bootstrap_ci(ens, single, labels, "auc", rounds=800, seed=20261210)
    assert r["point"] > 0
    assert r["excludes_zero"] and r["lo"] > 0


# ===========================================================================
# รายงานรวม + เกณฑ์ตัดสิน
# ===========================================================================

def _report_inputs(gap=0.0, extra_only_in_a=0):
    """สองโครงสร้างคะแนนเท่ากัน (gap=0) หรือ ensemble ดีกว่า (gap>0 ใน 3wzd)"""
    import random
    rng = random.Random(7)
    ids = ["L{:03d}".format(i) for i in range(300)]
    labels = {i: (1 if k < 30 else 0) for k, i in enumerate(ids)}
    a = {i: (rng.uniform(-10, -8) if labels[i] else rng.uniform(-9, -7)) for i in ids}
    # b ทำให้ active ดีขึ้นอีก gap เพื่อให้ MIN(a,b) เด่นกว่าเดี่ยว
    b = {i: (a[i] - (gap if labels[i] else 0.0)) for i in ids}
    for j in range(extra_only_in_a):
        a["X{:03d}".format(j)] = -8.0          # มีแค่ใน a เพื่อทดสอบการตัดชุด
        labels["X{:03d}".format(j)] = 1
    return {"vegfr2_4asd": a, "vegfr2_3wzd": b}, labels


def test_report_restricts_to_common_molecule_set():
    """🔴 โมเลกุลที่มีแค่โครงสร้างเดียวต้องถูกตัดออกก่อนคำนวณ"""
    scores, labels = _report_inputs(gap=0.0, extra_only_in_a=12)
    rep = ensemble_report(scores, labels, rounds=50, seed=20261210)
    assert rep["n_common"] == 300          # 12 ตัวที่มีแค่ใน a ต้องไม่ถูกนับ


def test_report_has_all_five_primary_metrics_for_every_variant():
    """ต้องรายงานตัวชี้วัดหลักครบห้าค่าสำหรับทุกตัวเลือก ไม่ว่าผลจะออกทางไหน"""
    scores, labels = _report_inputs(gap=0.0)
    rep = ensemble_report(scores, labels, rounds=50, seed=20261210)
    for name in ("vegfr2_4asd", "vegfr2_3wzd"):
        for m in PRIMARY_METRICS:
            assert m in rep["singles"][name]
    for method in ("min", "ecr"):
        for m in PRIMARY_METRICS:
            assert m in rep["ensemble"][method]["metrics"]


def test_report_says_not_helps_when_ensemble_equals_single():
    """ถ้า ensemble ไม่ดีกว่าเดี่ยว (สองโครงสร้างเหมือนกัน) ต้องสรุปว่าไม่ช่วย"""
    scores, labels = _report_inputs(gap=0.0)
    rep = ensemble_report(scores, labels, rounds=200, seed=20261210)
    assert rep["ensemble"]["min"]["helps"] is False


def test_report_decision_needs_both_conditions():
    """
    เกณฑ์ตัดสินต้องครบทั้งสองข้อ:
      - metrics ของ ensemble สูงกว่าทั้งสองเดี่ยว บน auc/ef1/bedroc20
      - CI ของผลต่างไม่คร่อมศูนย์ทั้งสามค่า
    """
    scores, labels = _report_inputs(gap=2.5)
    rep = ensemble_report(scores, labels, rounds=400, seed=20261210)
    ens = rep["ensemble"]["min"]
    higher = all(ens["metrics"][m] > rep["singles"]["vegfr2_4asd"][m]
                 and ens["metrics"][m] > rep["singles"]["vegfr2_3wzd"][m]
                 for m in DECISION_METRICS)
    cleared = all(ens["diff_vs_better"][m]["excludes_zero"]
                  and ens["diff_vs_better"][m]["lo"] > 0 for m in DECISION_METRICS)
    assert ens["helps"] == (higher and cleared)


def test_report_raises_without_common_molecules():
    scores = {"vegfr2_4asd": {"L1": -8.0}, "vegfr2_3wzd": {"L2": -9.0}}
    labels = {"L1": 1, "L2": 0}
    with pytest.raises(SetupError):
        ensemble_report(scores, labels, rounds=10, seed=1)


def test_report_reports_both_min_and_ecr():
    scores, labels = _report_inputs(gap=1.0)
    rep = ensemble_report(scores, labels, rounds=50, seed=20261210)
    assert "min" in rep["ensemble"] and "ecr" in rep["ensemble"]
    assert rep["verdict"]["primary"] == "min"
    assert rep["verdict"]["agree"] == (
        rep["ensemble"]["min"]["helps"] == rep["ensemble"]["ecr"]["helps"])


# ===========================================================================
# ความคงเส้นคงวาของอันดับ
# ===========================================================================

def test_stability_identical_orders():
    order = list(range(200))
    stab = ranking_stability(order, order, k_values=(10, 20, 50))
    assert stab["rbo"] == pytest.approx(1.0, abs=1e-6)
    assert stab["kuncheva"]["20"]["kuncheva"] == pytest.approx(1.0)


def test_stability_detects_shuffled_tail_keeps_head():
    """สลับเฉพาะหาง: หัวตารางยังซ้ำ -> Kuncheva@K เล็กยังสูง, RBO สะท้อนตำแหน่ง"""
    base = list(range(200))
    shuffled = base[:20] + base[20:][::-1]
    stab = ranking_stability(base, shuffled, k_values=(10, 20))
    assert stab["kuncheva"]["20"]["kuncheva"] == pytest.approx(1.0)
    assert stab["rbo"] < 1.0


# ===========================================================================
# ดึงคะแนนจากฐานข้อมูล (db-backed)
# ===========================================================================

def _add_vegfr2_receptors(db):
    ids = {}
    for name, state in (("vegfr2_4asd", "DFG-out"), ("vegfr2_3wzd", "DFG-in")):
        ids[name] = db.add_receptor(
            name=name, target="VEGFR2", file_hash=name + "0" * (64 - len(name)),
            box_center=(1.0, 2.0, 3.0), box_size=(22.0, 22.0, 22.0),
            pdb_id=name[-4:].upper(), chain="A", conformational_state=state)
    return ids


def _add_scored(db, run_id, rec_ids, cfg, smiles, source, per_receptor):
    from src.standardize import standardize_smiles
    std = standardize_smiles(smiles, cfg)
    mol_id = db.add_molecule(smiles=std.smiles, inchikey=std.inchikey, source=source)
    st_id = db.add_structure(molecule_id=mol_id, protonation_state="s0",
                             smiles=std.smiles, inchikey=std.inchikey)
    for rec_name, aff in per_receptor.items():
        if aff is None:
            continue
        job_id, _ = db.enqueue_job(structure_id=st_id, receptor_id=rec_ids[rec_name],
                                   exhaustiveness=8, seed=42, vina_version="1.2.7")
        db.complete_job(job_id=job_id, run_id=run_id, affinity=aff,
                        wall_seconds=1.0, cpu_seconds=1.0, vina_version="1.2.7")
    return mol_id, std.inchikey


def test_ensemble_vegfr2_affinities_takes_min_over_common(make_db, base_config):
    db = make_db()
    rec = _add_vegfr2_receptors(db)
    run_id = db.start_run(command="test")
    m1, _ = _add_scored(db, run_id, rec, base_config, "CCO", "crem",
                        {"vegfr2_4asd": -8.0, "vegfr2_3wzd": -9.3})
    m2, _ = _add_scored(db, run_id, rec, base_config, "CCCO", "crem",
                        {"vegfr2_4asd": -7.0, "vegfr2_3wzd": None})   # มีแค่โครงสร้างเดียว
    aff = ensemble_vegfr2_affinities(db, ["vegfr2_4asd", "vegfr2_3wzd"])
    assert m1 in aff and aff[m1]["affinity"] == pytest.approx(-9.3)   # MIN
    assert m2 not in aff                                              # ตัดตัวที่มีไม่ครบ


def test_scores_by_ligand_pairs_by_inchikey(make_db, base_config):
    from src.standardize import standardize_smiles
    db = make_db()
    rec = _add_vegfr2_receptors(db)
    run_id = db.start_run(command="test")
    _add_scored(db, run_id, rec, base_config, "CCO", "dude",
                {"vegfr2_4asd": -8.5, "vegfr2_3wzd": None})
    smiles_by_id = {"DUDE_A_1": "CCO", "DUDE_D_2": "c1ccccc1"}   # ตัวที่สองไม่มีคะแนน
    got = scores_by_ligand(db, "vegfr2_4asd", smiles_by_id, base_config)
    assert got == {"DUDE_A_1": pytest.approx(-8.5)}


# ===========================================================================
# CLI
# ===========================================================================

def test_main_requires_a_mode():
    """ไม่ระบุ --dude หรือ --rank ต้องฟ้องแบบอ่านรู้เรื่อง (SystemExit ของ argparse)"""
    with pytest.raises(SystemExit):
        main([])


def test_do_dude_end_to_end(make_db, base_config, tmp_path, monkeypatch):
    """
    เส้นทางเต็มของ ensemble --dude บนฐานข้อมูลสังเคราะห์:
    เตรียม dude_*.csv + คะแนนในฐานข้อมูล -> เขียน ensemble_dude.json
    """
    from src import ensemble as ens_mod
    import csv as _csv

    db = make_db()
    rec = _add_vegfr2_receptors(db)
    run_id = db.start_run(command="test")

    # โมเลกุล DUD-E จำลอง: active 10 ตัว (คะแนนดี) + decoy 40 ตัว (คะแนนแย่)
    actives = ["C" + "C" * i + "O" for i in range(10)]
    decoys = ["N" + "C" * i + "O" for i in range(40)]
    rows = []
    for k, smi in enumerate(actives):
        _add_scored(db, run_id, rec, base_config, smi, "dude",
                    {"vegfr2_4asd": -11.0 - k * 0.01, "vegfr2_3wzd": -11.2 - k * 0.01})
        rows.append({"ligand_id": "DUDE_A_{}".format(k), "smiles": smi, "label": 1})
    for k, smi in enumerate(decoys):
        _add_scored(db, run_id, rec, base_config, smi, "dude",
                    {"vegfr2_4asd": -7.0 + k * 0.001, "vegfr2_3wzd": -7.1 + k * 0.001})
        rows.append({"ligand_id": "DUDE_D_{}".format(k), "smiles": smi, "label": 0})

    out_dir = tmp_path / "proc"
    out_dir.mkdir()
    for name in ("vegfr2_4asd", "vegfr2_3wzd"):
        with open(out_dir / "dude_{}.csv".format(name), "w", newline="",
                  encoding="utf-8-sig") as fh:
            w = _csv.DictWriter(fh, fieldnames=["ligand_id", "smiles", "label"])
            w.writeheader()
            w.writerows(rows)

    from types import SimpleNamespace
    args = SimpleNamespace(
        receptors=["vegfr2_4asd", "vegfr2_3wzd"], out_dir=str(out_dir),
        n_boot=200, seed=20261210, ecr_sigma=None)

    # do_dude เปิด Database(path) เอง (from .db import Database) — ชี้ให้ใช้ฐานข้อมูล
    # ทดสอบตัวเดิม และกันไม่ให้ปิดฐานข้อมูลที่ fixture ยังถืออยู่
    import src.db as db_mod
    monkeypatch.setattr(db_mod, "Database", lambda *a, **k: db)
    monkeypatch.setattr(db, "close", lambda: None)

    code = ens_mod.do_dude(args, base_config)
    assert code == 0
    written = json.loads((out_dir / "ensemble_dude.json").read_text(encoding="utf-8"))
    assert written["n_common"] == 50
    assert written["n_actives"] == 10
    assert set(written["ensemble"]) == {"min", "ecr"}
    assert "helps" in written["ensemble"]["min"]
