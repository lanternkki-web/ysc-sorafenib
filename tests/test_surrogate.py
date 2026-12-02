# -*- coding: utf-8 -*-
"""
ชุดทดสอบ src/surrogate.py — โมเดลทำนายคะแนน docking (ข้อ 6)

หน้าที่ของ surrogate ในโครงงานนี้
---------------------------------------------------------------------------
docking จริงใช้เวลา 30-60 วินาทีต่อโมเลกุล ไลบรารีมีเป็นหมื่นตัว
surrogate ทำหน้าที่ "คัดออกก่อน" ว่าตัวไหนไม่น่าสนใจพอจะ dock จริง

🔴 ข้อควรระวังที่สำคัญที่สุด (README หลักการข้อ 4)
---------------------------------------------------------------------------
การจัดอันดับและสถิติทั้งหมดใช้คะแนน docking จริงเท่านั้น
ค่าที่โมเดลทำนายห้ามนำไปคิด RSPI เด็ดขาด

ดังนั้นความผิดพลาดที่แพงที่สุดของโมเดลนี้ไม่ใช่ "ทำนายคลาดเคลื่อน"
แต่คือ "ตัดโมเลกุลที่ดีจริงทิ้งไปก่อนที่มันจะได้ dock"
เพราะโมเลกุลที่ถูกตัดทิ้งจะไม่มีวันได้คะแนนจริง และไม่มีใครรู้ว่าพลาดไป
delta แบบ split-conformal จึงมีไว้เป็นระยะปลอดภัยก่อนตัดทิ้ง
"""

from __future__ import annotations

import copy

import numpy as np
import pytest

from src.db import Database
from src.surrogate import (
    FeatureSpec,
    featurize,
    predict_and_store,
    scaffold_split,
    train_surrogate,
)

# ไลบรารีจำลอง: 5 โครงหลัก x 8 หมู่แทนที่ = 40 โมเลกุล
# ใช้โครงหลักหลายแบบเพราะต้องทดสอบการแบ่งข้อมูลด้วย Bemis-Murcko scaffold
SCAFFOLDS = ["c1ccccc1", "c1ccncc1", "C1CCCCC1", "c1ccc2ccccc2c1", "C1CCNCC1"]
SUBSTITUENTS = ["C", "CC", "CCC", "O", "OC", "N", "NC", "F"]


def _library() -> list[str]:
    return [core + sub for core in SCAFFOLDS for sub in SUBSTITUENTS]


def _seed_training_data(db: Database, smiles_list: list[str],
                        n_scored: int | None = None) -> int:
    """
    ใส่โมเลกุลพร้อมคะแนน docking จริงลงฐานข้อมูล คืน receptor_id

    คะแนนถูกกำหนดให้ขึ้นกับน้ำหนักโมเลกุลแบบตรงไปตรงมา เพื่อให้โมเดล
    "มีอะไรให้เรียนรู้จริง" ถ้าใช้คะแนนสุ่มล้วน เทสต์จะผ่านแม้โมเดลพัง
    """
    from rdkit import Chem
    from rdkit.Chem import Descriptors

    receptor_id = db.add_receptor(
        name="craf_model", target="CRAF", file_hash="a" * 64,
        box_center=(10.0, 20.0, 30.0), box_size=(22.0, 22.0, 22.0),
    )
    run_id = db.start_run(command="seed training data")
    n_scored = len(smiles_list) if n_scored is None else n_scored

    for i, smi in enumerate(smiles_list):
        mol_id = db.add_molecule(
            smiles=smi, inchikey="LIBMOL{:06d}-AAAAAAAAAA-N".format(i), source="test")
        st_id = db.add_structure(
            molecule_id=mol_id, protonation_state="pH7.4_s0",
            smiles=smi, inchikey="LIBMOL{:06d}-AAAAAAAAAA-N".format(i))
        job_id, _ = db.enqueue_job(
            structure_id=st_id, receptor_id=receptor_id,
            exhaustiveness=8, seed=42, vina_version="1.2.7")

        if i < n_scored:
            mw = Descriptors.MolWt(Chem.MolFromSmiles(smi))
            db.complete_job(
                job_id=job_id, run_id=run_id, affinity=-7.0 - 0.01 * mw,
                wall_seconds=30.0, cpu_seconds=30.0, vina_version="1.2.7")

    db.finish_run(run_id)
    return receptor_id


# ===========================================================================
# 1. การแบ่งข้อมูลด้วย scaffold — รากฐานของ delta ที่เชื่อถือได้
# ===========================================================================

def test_scaffold_split_never_shares_a_scaffold(base_config):
    """
    โมเลกุลที่มีโครงหลักเดียวกัน ต้องไม่อยู่ทั้งสองฝั่งของการแบ่ง

    ถ้าโครงหลักเดียวกันรั่วไปอยู่ทั้งสองฝั่ง โมเดลจะเคยเห็นโครงนั้นมาแล้ว
    ตอนวัดผลจึงดูแม่นเกินจริง แล้ว delta ที่คำนวณได้จะแคบเกินไป
    ผลคือเราจะตัดโมเลกุลดี ๆ ทิ้งด้วยความมั่นใจผิด ๆ ซึ่งเป็นความเสียหาย
    ที่มองไม่เห็นเลยจนกว่าจะสายเกินแก้
    """
    from rdkit import Chem
    from rdkit.Chem.Scaffolds import MurckoScaffold

    smiles = _library()
    fit_idx, calib_idx = scaffold_split(smiles, train_fraction=0.8, seed=42)

    assert fit_idx and calib_idx, "ต้องมีข้อมูลทั้งสองฝั่ง"
    assert not (set(fit_idx) & set(calib_idx)), "ดัชนีต้องไม่ซ้ำกันสองฝั่ง"
    assert len(fit_idx) + len(calib_idx) == len(smiles), "ต้องไม่มีโมเลกุลตกหล่น"

    def scaffolds_of(indices):
        return {MurckoScaffold.MurckoScaffoldSmiles(
            mol=Chem.MolFromSmiles(smiles[i])) for i in indices}

    assert not (scaffolds_of(fit_idx) & scaffolds_of(calib_idx))


def test_scaffold_split_is_deterministic(base_config):
    """seed เดียวกันต้องได้การแบ่งเดิมเสมอ ไม่งั้นผลการทดลองซ้ำไม่ได้"""
    smiles = _library()
    first = scaffold_split(smiles, train_fraction=0.8, seed=42)
    second = scaffold_split(smiles, train_fraction=0.8, seed=42)
    assert first == second


# ===========================================================================
# 2. feature spec — กันการเอาโมเดลไปใช้ผิดชุดคุณลักษณะ
# ===========================================================================

def test_feature_spec_hash_changes_with_settings(base_config):
    """
    เปลี่ยนพารามิเตอร์ fingerprint แล้ว hash ต้องเปลี่ยน

    models.feature_spec_hash มีไว้กันไม่ให้เอาโมเดลเก่ามาทำนายด้วย
    คุณลักษณะคนละชุด ซึ่งจะได้ตัวเลขที่ดูสมเหตุสมผลแต่ไม่มีความหมาย
    """
    cfg = copy.deepcopy(base_config)
    spec_a = FeatureSpec.from_config(cfg)

    cfg["filters"]["morgan_bits"] = int(cfg["filters"]["morgan_bits"]) // 2
    spec_b = FeatureSpec.from_config(cfg)

    assert spec_a.hash() != spec_b.hash()
    assert spec_a.hash() == FeatureSpec.from_config(base_config).hash()


def test_featurize_returns_one_row_per_molecule(base_config):
    """รูปร่างของเมทริกซ์ต้องตรงกับจำนวนโมเลกุลและความยาวของ feature spec"""
    smiles = _library()[:6]
    spec = FeatureSpec.from_config(base_config)
    X = featurize(smiles, base_config)

    assert X.shape == (len(smiles), spec.n_features)
    assert np.isfinite(X).all(), "ห้ามมี NaN หรือ inf หลุดเข้าโมเดล"


# ===========================================================================
# 3. ความไม่แน่นอน และ delta แบบ split-conformal
# ===========================================================================

def test_uncertainty_is_the_spread_across_trees(tmp_path, base_config):
    """
    uncertainty ต้องเป็นส่วนเบี่ยงเบนมาตรฐานของค่าทำนายข้าม estimators_ จริง ๆ

    schema.sql ระบุความหมายของคอลัมน์นี้ไว้ชัดเจน ถ้าเก็บค่าอื่นลงไป
    ชั้น cascade ที่ใช้ค่านี้ตัดสินใจจะทำงานบนตัวเลขที่ไม่ใช่สิ่งที่คิด
    """
    db = Database(tmp_path / "t.sqlite", config=copy.deepcopy(base_config), worker_id="T")
    db.init_schema()
    receptor_id = _seed_training_data(db, _library())

    run_id = db.start_run(command="train")
    trained = train_surrogate(db, receptor_id=receptor_id, config=base_config,
                              run_id=run_id, al_round=0)
    predict_and_store(db, trained, config=base_config)

    row = db.conn.execute(
        """SELECT p.predicted_affinity, p.uncertainty, s.smiles
             FROM predictions p
             JOIN structures s ON s.id = p.structure_id
            WHERE p.model_id = ? LIMIT 1""",
        (trained.model_id,)).fetchone()

    X = featurize([row["smiles"]], base_config)

    # ค่าที่เก็บต้องตรงกับที่โมเดลบอก ไม่ว่าโมเดลจะเป็นตระกูลไหน
    mean, std = trained.model.predict_with_uncertainty(X)
    assert row["predicted_affinity"] == pytest.approx(float(mean[0]), abs=1e-6)
    assert row["uncertainty"] == pytest.approx(float(std[0]), abs=1e-6)

    # และสำหรับ random forest ค่านั้นต้องเป็นการกระจายข้ามต้นไม้จริง ๆ
    if trained.model.algo == "RandomForestRegressor":
        per_tree = np.array(
            [est.predict(X)[0] for est in trained.model._mean.estimators_])
        assert row["uncertainty"] == pytest.approx(float(per_tree.std()), abs=1e-6)
    db.close()


def test_delta_covers_the_promised_share_of_residuals(tmp_path, base_config):
    """
    delta ต้องครอบคลุมความคลาดเคลื่อนบนชุด calibration ตามสัดส่วนที่ประกาศไว้

    นี่คือคำสัญญาทั้งหมดของ split-conformal: ไม่ได้บอกว่าโมเดลแม่น
    แต่บอกว่า "ถ้าเผื่อระยะเท่านี้ จะพลาดไม่เกินกี่เปอร์เซ็นต์"
    ถ้าข้อนี้พัง ระยะปลอดภัยก่อนตัดโมเลกุลทิ้งจะไม่มีความหมายเลย
    """
    db = Database(tmp_path / "t.sqlite", config=copy.deepcopy(base_config), worker_id="T")
    db.init_schema()
    receptor_id = _seed_training_data(db, _library())

    run_id = db.start_run(command="train")
    trained = train_surrogate(db, receptor_id=receptor_id, config=base_config,
                              run_id=run_id, al_round=0)

    quantile = float(base_config["surrogate"]["conformal_quantile"])
    residuals = np.asarray(trained.calibration_residuals)

    assert trained.delta >= 0.0
    assert np.mean(residuals <= trained.delta) >= quantile
    db.close()


def test_delta_is_stored_on_the_model_row(tmp_path, base_config):
    """delta ต้องถูกบันทึกลงฐานข้อมูล ไม่ใช่มีอยู่แค่ในหน่วยความจำตอนรัน"""
    db = Database(tmp_path / "t.sqlite", config=copy.deepcopy(base_config), worker_id="T")
    db.init_schema()
    receptor_id = _seed_training_data(db, _library())

    run_id = db.start_run(command="train")
    trained = train_surrogate(db, receptor_id=receptor_id, config=base_config,
                              run_id=run_id, al_round=0)

    row = db.conn.execute(
        "SELECT delta_calibration FROM models WHERE id = ?", (trained.model_id,)).fetchone()
    assert row["delta_calibration"] == pytest.approx(trained.delta)
    db.close()


# ===========================================================================
# 4. provenance — กฎข้อ 2 ของโครงงาน
# ===========================================================================

def test_training_records_full_provenance(tmp_path, base_config):
    """
    แถวใน models ต้องบอกได้ว่าโมเดลนี้เทรนในรอบไหน ด้วยข้อมูลกี่ตัว
    อัลกอริทึมอะไร พารามิเตอร์อะไร และคุณลักษณะชุดไหน

    active learning เทรนโมเดลใหม่หลายรอบ ถ้าไม่บันทึกไว้จะอธิบายไม่ได้ว่า
    ทำไมรอบนั้นถึงเลือก dock โมเลกุลตัวนี้
    """
    db = Database(tmp_path / "t.sqlite", config=copy.deepcopy(base_config), worker_id="T")
    db.init_schema()
    receptor_id = _seed_training_data(db, _library())

    run_id = db.start_run(command="train surrogate")
    trained = train_surrogate(db, receptor_id=receptor_id, config=base_config,
                              run_id=run_id, al_round=2)

    row = db.conn.execute(
        """SELECT m.*, r.config_hash
             FROM models m JOIN runs r ON r.id = m.run_id
            WHERE m.id = ?""", (trained.model_id,)).fetchone()

    assert row["run_id"] == run_id
    assert row["receptor_id"] == receptor_id
    assert row["al_round"] == 2
    # บันทึกชื่อโมเดลที่ใช้จริง ไม่ใช่ชื่อที่ตายตัว เพราะเปลี่ยนได้ใน config
    assert row["algo"] == base_config["surrogate"]["algo"]
    assert row["n_train"] == trained.n_train
    assert row["feature_spec_hash"] == FeatureSpec.from_config(base_config).hash()
    assert row["hyperparams_json"], "ต้องบันทึกพารามิเตอร์ที่ใช้เทรนไว้ด้วย"
    db.close()


def test_predictions_link_to_their_model(tmp_path, base_config):
    """ค่าทำนายทุกแถวต้องผูกกับโมเดลที่ผลิตมัน และห้ามซ้ำต่อโมเดลหนึ่งตัว"""
    db = Database(tmp_path / "t.sqlite", config=copy.deepcopy(base_config), worker_id="T")
    db.init_schema()
    receptor_id = _seed_training_data(db, _library())

    run_id = db.start_run(command="train")
    trained = train_surrogate(db, receptor_id=receptor_id, config=base_config,
                              run_id=run_id, al_round=0)
    n_written = predict_and_store(db, trained, config=base_config)

    rows = db.conn.execute(
        "SELECT COUNT(*) AS n FROM predictions WHERE model_id = ?",
        (trained.model_id,)).fetchone()
    assert rows["n"] == n_written > 0

    # เรียกซ้ำต้องไม่ทำให้เกิดแถวซ้ำ (UNIQUE (model_id, structure_id))
    predict_and_store(db, trained, config=base_config)
    again = db.conn.execute(
        "SELECT COUNT(*) AS n FROM predictions WHERE model_id = ?",
        (trained.model_id,)).fetchone()
    assert again["n"] == rows["n"]
    db.close()


# ===========================================================================
# 5. ปฏิเสธอย่างชัดเจนเมื่อข้อมูลไม่พอ
# ===========================================================================

def test_too_few_training_rows_raises_clear_error(tmp_path, base_config):
    """
    ข้อมูลน้อยเกินไปต้องแจ้งให้ชัด ไม่ใช่เทรนโมเดลที่ไร้ความหมายออกมา

    โมเดลที่เทรนจากข้อมูล 5 ตัวยังคืนค่าทำนายออกมาได้ตามปกติ
    ซึ่งอันตรายกว่าการพัง เพราะไม่มีสัญญาณบอกว่าอย่าเชื่อตัวเลขนั้น
    """
    db = Database(tmp_path / "t.sqlite", config=copy.deepcopy(base_config), worker_id="T")
    db.init_schema()
    receptor_id = _seed_training_data(db, _library(), n_scored=5)

    run_id = db.start_run(command="train")
    with pytest.raises(ValueError, match="น้อยเกินไป"):
        train_surrogate(db, receptor_id=receptor_id, config=base_config,
                        run_id=run_id, al_round=0)
    db.close()


# ===========================================================================
# 6. ต่อเข้ากับ CLI รวม
# ===========================================================================

def test_cli_knows_surrogate_step():
    """CLI รวมต้องรู้จักขั้นตอนนี้ ไม่งั้นผู้ใช้หาไม่เจอว่ามีเครื่องมือนี้อยู่"""
    from src.cli import STEPS
    assert "surrogate" in {name for name, _module, _desc in STEPS}


# ===========================================================================
# โมเดลหลัก — เปลี่ยนเป็น XGBoost ตามคำแนะนำของผู้เชี่ยวชาญ
# ===========================================================================

def _toy(n=240, seed=0):
    import numpy as np
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 12))
    y = 2.0 * X[:, 0] - 1.5 * X[:, 1] + rng.normal(scale=0.3, size=n)
    return X, y


def _cfg(algo, hyperparams):
    return {"surrogate": {"algo": algo, "hyperparams": dict(hyperparams)},
            "select": {"random_seed": 42}}


def test_random_forest_still_works(monkeypatch):
    """ของเดิมต้องไม่พัง ผลเก่าที่รันไว้แล้วต้องยังสร้างซ้ำได้"""
    from src.surrogate import build_surrogate

    X, y = _toy()
    model = build_surrogate(_cfg("RandomForestRegressor",
                                 {"n_estimators": 30, "random_state": 42}))
    model.fit(X, y)
    mean, std = model.predict_with_uncertainty(X)

    assert mean.shape == (len(y),) and std.shape == (len(y),)
    assert (std >= 0).all()


def test_xgboost_gives_mean_and_uncertainty():
    """XGBoost ไม่มี estimators_ จึงต้องมีวิธีหาค่าความไม่แน่นอนของตัวเอง"""
    from src.surrogate import build_surrogate

    X, y = _toy()
    model = build_surrogate(_cfg("XGBRegressor",
                                 {"n_estimators": 60, "random_state": 42,
                                  "subsample": 0.8, "colsample_bytree": 0.6}))
    model.fit(X, y)
    mean, std = model.predict_with_uncertainty(X)

    assert mean.shape == (len(y),) and std.shape == (len(y),)
    assert (std >= 0).all()
    import numpy as np
    assert np.corrcoef(mean, y)[0, 1] > 0.8, "ทำนายไม่ได้เรื่องเลย"


def test_uncertainty_must_actually_vary():
    """
    🔴 ค่าความไม่แน่นอนที่เท่ากันทุกตัว ทำให้ active learning พังเงียบ ๆ

    กลยุทธ์ uncertainty และ ucb เรียงโมเลกุลด้วยค่านี้ ถ้ามันคงที่
    การเรียงจะกลายเป็นการสุ่ม แต่ผลลัพธ์ยังออกมาเป็นตัวเลขสวยงามตามปกติ
    ไม่มีอะไรฟ้องว่ากลยุทธ์ที่กำลังวัดอยู่ไม่ได้ทำงานจริง
    """
    import numpy as np

    from src.surrogate import build_surrogate

    X, y = _toy()
    model = build_surrogate(_cfg("XGBRegressor",
                                 {"n_estimators": 60, "random_state": 42,
                                  "subsample": 0.8, "colsample_bytree": 0.6}))
    model.fit(X, y)
    _, std = model.predict_with_uncertainty(X)

    assert std.std() > 1e-6, "ค่าความไม่แน่นอนคงที่ — active learning จะกลายเป็นการสุ่ม"


def test_an_unknown_algorithm_is_refused():
    """ชื่อโมเดลที่พิมพ์ผิดใน config ต้องล้มทันที ไม่ใช่เงียบแล้วใช้ค่าเริ่มต้น"""
    from src.errors import SetupError
    from src.surrogate import build_surrogate

    with pytest.raises(SetupError) as exc:
        build_surrogate(_cfg("XGBoost", {}))        # ชื่อจริงคือ XGBRegressor
    assert "XGBRegressor" in str(exc.value)


def test_cascade_and_surrogate_build_the_same_model():
    """
    🔴 สองที่นี้ต้องสร้างโมเดลจากทางเดียวกัน

    cascade จำลองว่า active learning จะได้ผลแค่ไหน ถ้ามันเทรนคนละโมเดล
    กับที่ใช้จริง สิ่งที่วัดได้จะไม่ใช่สิ่งที่จะเกิดขึ้นจริง
    เดิมทั้งสองไฟล์เขียน RandomForestRegressor แยกกันคนละที่
    """
    import inspect

    from src import cascade

    src = inspect.getsource(cascade)
    assert "build_surrogate" in src, "cascade ไม่ได้ใช้ตัวสร้างโมเดลร่วม"
    assert "RandomForestRegressor" not in src, "cascade ยังสร้างโมเดลเอง"


def test_the_model_we_run_is_the_model_we_benchmarked():
    """
    🔴 ไฮเปอร์พารามิเตอร์ใน config ต้องตรงกับที่ใช้ตอนเทียบโมเดล

    ml-benchmark เป็นหลักฐานทั้งหมดที่ใช้ตอบว่า "ทำไมเลือก XGBoost"
    ถ้าตัวที่รันจริงในไปป์ไลน์ตั้งค่าคนละชุดกับตัวที่เอาไปเทียบ
    หลักฐานนั้นไม่ได้พูดถึงโมเดลที่เราใช้จริงเลย

    และจะไม่มีอะไรฟ้อง เพราะทั้งสองฝั่งยังทำงานได้ปกติทุกอย่าง
    """
    from src.db import load_config
    from src.ml_benchmark import FACTORIES

    config = load_config("config/config.yaml")
    scfg = config["surrogate"]
    if scfg["algo"] != "XGBRegressor":
        pytest.skip("config ยังไม่ได้ใช้ XGBoost")

    benchmarked = FACTORIES["xgboost"](int(config["select"]["random_seed"]))
    ref = benchmarked.get_params()

    for key, value in dict(scfg["hyperparams"]).items():
        assert key in ref, "ไม่มีพารามิเตอร์ {} ในตัวที่เอาไปเทียบ".format(key)
        assert ref[key] == value, (
            "{}: config ตั้ง {!r} แต่ตอนเทียบใช้ {!r}".format(key, value, ref[key]))


# ===========================================================================
# ค่าความไม่แน่นอนแบบ seed ensemble
# ===========================================================================

def _xgb_cfg(method, **over):
    hp = {"n_estimators": 40, "max_depth": 4, "subsample": 0.8,
          "colsample_bytree": 0.6, "random_state": 42, "n_jobs": 2,
          "tree_method": "hist", "device": "cpu", "verbosity": 0}
    hp.update(over.pop("hyperparams", {}))
    cfg = {"surrogate": {"algo": "XGBRegressor", "hyperparams": hp,
                         "uncertainty_method": method, "n_ensemble": 4},
           "select": {"random_seed": 42}}
    cfg["surrogate"].update(over)
    return cfg


def test_seed_ensemble_gives_varying_uncertainty():
    """
    แนวคิดเดียวกับ random forest — เทรนหลายตัวที่เห็นข้อมูลไม่เหมือนกัน
    แล้ววัดว่ามันเห็นไม่ตรงกันแค่ไหน
    """
    import numpy as np

    from src.surrogate import build_surrogate

    X, y = _toy()
    model = build_surrogate(_xgb_cfg("seed_ensemble")).fit(X, y)
    mean, std = model.predict_with_uncertainty(X)

    assert mean.shape == std.shape == (len(y),)
    assert (std >= 0).all()
    assert std.std() > 1e-6, "ค่าความไม่แน่นอนคงที่"
    assert np.corrcoef(mean, y)[0, 1] > 0.8


def test_seed_ensemble_refuses_when_members_would_be_identical():
    """
    🔴 ถ้าสมาชิกทุกตัวเหมือนกัน ค่าความไม่แน่นอนจะเป็นศูนย์ทั้งหมด

    XGBoost เป็นอัลกอริทึมกำหนดแน่นอน การเปลี่ยนแค่ random_state ไม่ทำให้
    ได้ต้นไม้ต่างกัน ถ้าไม่มี subsample หรือ colsample_bytree น้อยกว่า 1
    สมาชิกทุกตัวจะเหมือนกันเป๊ะ แล้ว active learning จะกลายเป็นการสุ่ม
    โดยที่ผลยังออกมาเป็นตัวเลขปกติทุกอย่าง ไม่มีอะไรฟ้อง

    จึงต้องล้มตั้งแต่ตอนเทรน พร้อมบอกว่าต้องแก้อะไร
    """
    from src.errors import SetupError
    from src.surrogate import build_surrogate

    X, y = _toy()
    cfg = _xgb_cfg("seed_ensemble",
                   hyperparams={"subsample": 1.0, "colsample_bytree": 1.0})

    with pytest.raises(SetupError) as exc:
        build_surrogate(cfg).fit(X, y)
    assert "subsample" in str(exc.value)


def test_quantile_method_is_still_available():
    """เก็บวิธีเดิมไว้ให้สร้างผลที่เคยรายงานไว้ซ้ำได้"""
    from src.surrogate import build_surrogate

    X, y = _toy()
    model = build_surrogate(_xgb_cfg("quantile")).fit(X, y)
    _, std = model.predict_with_uncertainty(X)
    assert std.std() > 1e-6


def test_an_unknown_uncertainty_method_is_refused():
    from src.errors import SetupError
    from src.surrogate import build_surrogate

    with pytest.raises(SetupError) as exc:
        build_surrogate(_xgb_cfg("เดาเอา"))
    assert "seed_ensemble" in str(exc.value)
