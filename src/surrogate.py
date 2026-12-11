# -*- coding: utf-8 -*-
"""
surrogate.py — โมเดลทำนายคะแนน docking (ตอนที่ 6)

หน้าที่ของโมดูลนี้
---------------------------------------------------------------------------
docking จริงใช้เวลา 30-60 วินาทีต่อโมเลกุล ไลบรารีมีเป็นหมื่นตัว
การ dock ทุกตัวจึงใช้เวลาหลายวัน โมเดลนี้ทำนายคะแนนล่วงหน้าในเสี้ยววินาที
เพื่อตัดสินว่าตัวไหนควรได้คิว dock จริงก่อน

🔴 ขอบเขตการใช้งานที่ห้ามล้ำเส้น (README หลักการออกแบบข้อ 4)
---------------------------------------------------------------------------
การจัดอันดับและสถิติทั้งหมดใช้คะแนน docking จริงเท่านั้น
ค่าที่โมเดลนี้ทำนาย **ห้าม** นำไปคิด RSPI หรือจัดอันดับผลสุดท้าย

เหตุผล: ค่าทำนายคือการเดาที่เรียนมาจากข้อมูลไม่กี่ร้อยตัว ถ้าเอาไปปนกับ
คะแนนจริงในตารางผลลัพธ์ จะไม่มีใครแยกออกว่าอันดับไหนมาจากการคำนวณจริง
และอันดับไหนมาจากการเดา ซึ่งทำให้ผลทั้งงานอธิบายไม่ได้

ทำไมต้องมี delta แบบ split-conformal
---------------------------------------------------------------------------
ความผิดพลาดที่แพงที่สุดของตัวกรองไม่ใช่ "ทำนายคลาดเคลื่อน"
แต่คือ "ตัดโมเลกุลที่ดีจริงทิ้งก่อนที่มันจะได้ dock" เพราะโมเลกุลที่ถูกตัด
จะไม่มีวันได้คะแนนจริง และไม่มีใครรู้เลยว่าพลาดอะไรไป

delta คือระยะปลอดภัยที่คำนวณจากความคลาดเคลื่อนจริงบนชุด calibration
ที่โมเดลไม่เคยเห็น พร้อมคำสัญญาว่า "ถ้าเผื่อระยะเท่านี้ก่อนตัดทิ้ง
จะตัดผิดไม่เกิน (1 - quantile) ของกรณีทั้งหมด"

ทิศทางของ delta
---------------------------------------------------------------------------
คะแนน docking ยิ่งติดลบมากยิ่งดี โมเลกุลจะถูกตัดทิ้งผิดเมื่อค่าจริง
"ดีกว่า" ที่โมเดลทำนาย นั่นคือ y_true < y_pred

residual ที่เราสนใจจึงเป็น (y_pred - y_true) ด้านเดียว และเกณฑ์ตัดทิ้งคือ
    เก็บไว้ dock ถ้า  (predicted_affinity - delta) <= เกณฑ์ที่ตั้งไว้

วิธีใช้
---------------------------------------------------------------------------
    python -m src.cli surrogate --receptor craf_model
    python -m src.cli surrogate --receptor craf_model --al-round 1
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

from .db import Database, canonical_json, hash_text, load_config
from .errors import SetupError

# คุณลักษณะเชิงกายภาพที่ป้อนเข้าโมเดล — ใช้ชื่อเดียวกับ filters.MolecularProperties
# เพื่อให้ "คุณสมบัติ" หมายถึงสิ่งเดียวกันตลอดทั้งโครงงาน
DESCRIPTOR_NAMES = (
    "mw", "clogp", "hbd", "hba", "tpsa",
    "n_rotatable", "n_rings", "n_heavy_atoms", "qed",
)


# ===========================================================================
# คุณลักษณะ (features)
# ===========================================================================

@dataclass(frozen=True)
class FeatureSpec:
    """
    นิยามว่าโมเดลกินอะไรเข้าไป พร้อม hash สำหรับบันทึกลง models.feature_spec_hash

    ทำไมต้องมี hash
    ------------------------------------------------------------------
    โมเดลที่เทรนด้วย fingerprint 2048 บิต เอาไปทำนายด้วย 1024 บิตจะยังรันได้
    ถ้าจำนวนคอลัมน์บังเอิญตรงกัน และคืนตัวเลขที่ดูสมเหตุสมผลออกมา
    แต่ตัวเลขนั้นไม่มีความหมายเลย hash ทำให้ตรวจเจอก่อนใช้งาน
    """
    use_morgan: bool
    morgan_radius: int
    morgan_bits: int
    use_descriptors: bool
    descriptor_names: tuple[str, ...]

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> "FeatureSpec":
        fcfg = config["filters"]
        feat = config["surrogate"]["features"]
        return cls(
            use_morgan=bool(feat["use_morgan"]),
            morgan_radius=int(fcfg["morgan_radius"]),
            morgan_bits=int(fcfg["morgan_bits"]),
            use_descriptors=bool(feat["use_descriptors"]),
            descriptor_names=DESCRIPTOR_NAMES,
        )

    @property
    def n_features(self) -> int:
        n = self.morgan_bits if self.use_morgan else 0
        if self.use_descriptors:
            n += len(self.descriptor_names)
        return n

    def hash(self) -> str:
        return hash_text(canonical_json({
            "use_morgan": self.use_morgan,
            "morgan_radius": self.morgan_radius,
            "morgan_bits": self.morgan_bits,
            "use_descriptors": self.use_descriptors,
            "descriptor_names": list(self.descriptor_names),
        }))[:32]


def featurize(smiles_list: Sequence[str], config: Mapping[str, Any]) -> np.ndarray:
    """
    แปลง SMILES เป็นเมทริกซ์ตัวเลขที่โมเดลใช้ได้ คืนรูปร่าง (n_molecules, n_features)

    ใช้ fingerprint ตัวเดียวกับที่ filters.py และ select.py ใช้ เพื่อไม่ให้
    "ความคล้ายของโมเลกุล" มีความหมายต่างกันคนละที่ในโครงงานเดียวกัน
    """
    from rdkit import Chem
    from rdkit.Chem import Crippen, Descriptors, Lipinski, QED, rdMolDescriptors

    from .filters import _morgan_generator

    spec = FeatureSpec.from_config(config)
    gen = _morgan_generator(spec.morgan_radius, spec.morgan_bits) if spec.use_morgan else None

    rows = np.zeros((len(smiles_list), spec.n_features), dtype=np.float64)
    for i, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            raise ValueError("อ่าน SMILES ไม่ได้ที่ตำแหน่ง {}: {!r}".format(i, smi))

        offset = 0
        if gen is not None:
            fp = gen.GetFingerprint(mol)
            arr = np.zeros((spec.morgan_bits,), dtype=np.float64)
            for bit in fp.GetOnBits():
                arr[bit] = 1.0
            rows[i, :spec.morgan_bits] = arr
            offset = spec.morgan_bits

        if spec.use_descriptors:
            values = {
                "mw": Descriptors.MolWt(mol),
                "clogp": Crippen.MolLogP(mol),
                "hbd": float(Lipinski.NumHDonors(mol)),
                "hba": float(Lipinski.NumHAcceptors(mol)),
                "tpsa": Descriptors.TPSA(mol),
                "n_rotatable": float(Lipinski.NumRotatableBonds(mol)),
                "n_rings": float(rdMolDescriptors.CalcNumRings(mol)),
                "n_heavy_atoms": float(mol.GetNumHeavyAtoms()),
                "qed": QED.qed(mol),
            }
            rows[i, offset:] = [values[name] for name in spec.descriptor_names]

    if not np.isfinite(rows).all():
        raise ValueError("คำนวณคุณลักษณะได้ค่าที่ไม่ใช่ตัวเลข (NaN/inf) — ตรวจ SMILES ต้นทาง")
    return rows


# ===========================================================================
# การแบ่งข้อมูลด้วยโครงหลัก (Bemis-Murcko scaffold)
# ===========================================================================

def scaffold_split(
    smiles_list: Sequence[str],
    train_fraction: float,
    seed: int,
) -> tuple[list[int], list[int]]:
    """
    แบ่งข้อมูลโดยให้โมเลกุลที่มีโครงหลักเดียวกันอยู่ฝั่งเดียวกันเสมอ

    ทำไมไม่แบ่งแบบสุ่มธรรมดา
    ------------------------------------------------------------------
    อนุพันธ์ของซอราเฟนิบจำนวนมากต่างกันแค่หมู่แทนที่เล็ก ๆ ถ้าแบ่งแบบสุ่ม
    โมเลกุลที่แทบจะเป็นตัวเดียวกันจะไปอยู่ทั้งสองฝั่ง โมเดลจึงเหมือน
    "เคยเห็นข้อสอบมาก่อน" ทำให้ความคลาดเคลื่อนที่วัดได้ต่ำกว่าความจริง

    ผลตามมาคือ delta จะแคบเกินไป แล้วเราจะตัดโมเลกุลดี ๆ ทิ้งด้วยความมั่นใจ
    ที่ไม่มีมูล ซึ่งเป็นความเสียหายที่ไม่มีอะไรไปตรวจเจอได้ในภายหลัง
    """
    import random

    from rdkit import Chem
    from rdkit.Chem.Scaffolds import MurckoScaffold

    if not 0.0 < train_fraction < 1.0:
        raise ValueError("train_fraction ต้องอยู่ระหว่าง 0 ถึง 1 ได้รับ {}".format(train_fraction))

    groups: dict[str, list[int]] = {}
    for i, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            raise ValueError("อ่าน SMILES ไม่ได้ที่ตำแหน่ง {}: {!r}".format(i, smi))
        scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol)
        groups.setdefault(scaffold, []).append(i)

    if len(groups) < 2:
        raise ValueError(
            "มีโครงหลักเพียงแบบเดียว แบ่งแบบ scaffold ไม่ได้ — "
            "ชุดข้อมูลนี้ประเมินการทำนายโครงใหม่ไม่ได้อยู่แล้ว")

    # เรียงตามชื่อก่อนเสมอ แล้วค่อยสุ่มด้วย seed
    # เพื่อให้ผลไม่ขึ้นกับลำดับที่ dict เก็บข้อมูล ซึ่งอาจต่างกันระหว่างรัน
    ordered = sorted(groups)
    random.Random(seed).shuffle(ordered)

    target = int(round(train_fraction * len(smiles_list)))
    fit: list[int] = []
    calib: list[int] = []
    for name in ordered:
        # กลุ่มสุดท้ายต้องไปฝั่ง calibration เสมอ ถ้าฝั่งนั้นยังว่างอยู่
        if len(fit) < target and (calib or name != ordered[-1]):
            fit.extend(groups[name])
        else:
            calib.extend(groups[name])

    if not fit or not calib:
        raise ValueError("แบ่งข้อมูลแล้วมีฝั่งที่ว่าง — ต้องมีโครงหลักอย่างน้อยสองแบบ")
    return sorted(fit), sorted(calib)


# ===========================================================================
# การเทรน
# ===========================================================================

@dataclass
class TrainedSurrogate:
    """โมเดลที่เทรนเสร็จแล้ว พร้อมทุกอย่างที่ต้องใช้ตอนทำนายและตอนอธิบายผล"""
    model: Any
    feature_spec: FeatureSpec
    receptor_id: int
    al_round: int
    n_train: int
    delta: float
    calibration_residuals: np.ndarray
    metrics: dict[str, float] = field(default_factory=dict)
    model_id: int = -1


def _load_training_rows(db: Database, receptor_id: int) -> list[Any]:
    """ดึงโครงสร้างที่มีคะแนน docking จริงของ receptor นี้"""
    return db.conn.execute(
        """
        SELECT st.id AS structure_id, st.smiles AS smiles, sc.affinity AS affinity
          FROM scores sc
          JOIN jobs j       ON j.id = sc.job_id
          JOIN structures st ON st.id = j.structure_id
         WHERE j.receptor_id = ?
         ORDER BY st.id
        """,
        (receptor_id,),
    ).fetchall()


# ===========================================================================
# ตัวสร้างโมเดลร่วม
#
# 🔴 ที่เดียวในโครงงานที่สร้างโมเดล surrogate
# ---------------------------------------------------------------------------
# เดิม src/surrogate.py และ src/cascade.py ต่างเขียน RandomForestRegressor
# ของตัวเองแยกกัน ซึ่งอันตราย เพราะ cascade มีหน้าที่จำลองว่า active learning
# จะได้ผลแค่ไหน ถ้ามันเทรนคนละโมเดลกับที่ใช้จริง สิ่งที่วัดได้จะไม่ใช่
# สิ่งที่จะเกิดขึ้นจริง และไม่มีอะไรฟ้องเลยเพราะตัวเลขยังออกมาปกติ
#
# ทำไมเป็น XGBoost
# ---------------------------------------------------------------------------
# ข้อเสนอข้อ 6.4 กำหนด "การถดถอยแบบ gradient boosting" เป็นแบบจำลองหลัก
# เดิมระบุ LightGBM ไว้ในวงเล็บ แต่โค้ดกลับใช้ random forest ซึ่งข้อเสนอ
# ให้เป็นแค่ตัวอ้างอิง ผู้เชี่ยวชาญแนะนำให้ใช้ XGBoost จึงเปลี่ยนตัวที่
# นำมาใช้ โดยวิธีการยังเป็น gradient boosting เหมือนเดิม
#
# 🔴 ห้ามเขียนในเล่มว่า XGBoost ดีกว่า LightGBM
# ทดสอบแบบจับคู่ครบหกตัววัดแล้ว ช่วงความเชื่อมั่นคร่อมศูนย์ทั้งหมด
# ที่เขียนได้คือ XGBoost ดีกว่า ridge และ random forest อย่างมีนัยสำคัญ
# ===========================================================================

#: ควอนไทล์ที่ใช้เมื่อเลือกวิธี quantile
QUANTILE_LOW, QUANTILE_HIGH = 0.1, 0.9

SURROGATE_ALGOS = ("RandomForestRegressor", "XGBRegressor")

#: วิธีหาค่าความไม่แน่นอนรายโมเลกุล
#
#   tree_spread     การกระจายของค่าทำนายข้ามต้นไม้ (เฉพาะ random forest)
#   seed_ensemble   เทรนหลายตัวด้วย seed ต่างกัน แล้ววัดว่าเห็นไม่ตรงกันแค่ไหน
#   quantile        ครึ่งหนึ่งของความกว้างช่วง q10 ถึง q90
#
# 🔴 สองวิธีแรกกับวิธีที่สามตอบคนละคำถาม
# ------------------------------------------------------------------------
# tree_spread และ seed_ensemble ตอบว่า "โมเลกุลตัวนี้อยู่นอกบริเวณที่โมเดล
# เคยเห็นข้อมูลไหม" ซึ่งคือสิ่งที่ active learning ต้องการ
# quantile ตอบว่า "ตรงบริเวณนี้ข้อมูลกระจายแค่ไหน" ซึ่งเป็นคนละเรื่อง
#
# วัดจริงบนข้อมูลชุดเดียวกัน 4,012 ตัว เทียบกับ random forest
#     กลยุทธ์ uncertainty   tree_spread 60%   quantile 25%
# ต่างกัน 35 จุด เพราะ quantile เรียงโมเลกุลด้วยสัญญาณที่ไม่ใช่สิ่งที่ถาม
UNCERTAINTY_METHODS = ("tree_spread", "seed_ensemble", "quantile")

DEFAULT_N_ENSEMBLE = 5


class Surrogate:
    """
    โมเดลทำนายคะแนน docking พร้อมค่าความไม่แน่นอนรายโมเลกุล

    ค่าความไม่แน่นอนคือหัวใจของกลยุทธ์ uncertainty และ ucb ในตอนที่ 7
    โมเดลสองตระกูลหามันคนละวิธี

      RandomForestRegressor   ส่วนเบี่ยงเบนมาตรฐานของค่าทำนายข้ามต้นไม้
      XGBRegressor            ครึ่งหนึ่งของความกว้างช่วง q10 ถึง q90
                              จาก quantile regression สองตัวเพิ่ม

    ทั้งสองวิธีตอบคำถามเดียวกันคือ "โมเดลมั่นใจกับโมเลกุลตัวนี้แค่ไหน"
    และสูงขึ้นเมื่อโมเลกุลอยู่นอกบริเวณที่เคยเห็นข้อมูลมา
    """

    def __init__(self, algo: str, hyperparams: Mapping[str, Any],
                 uncertainty_method: str = "", n_ensemble: int = DEFAULT_N_ENSEMBLE):
        self.algo = str(algo)
        self.hyperparams = dict(hyperparams)
        self.uncertainty_method = str(uncertainty_method) or (
            "tree_spread" if self.algo == "RandomForestRegressor" else "seed_ensemble")
        self.n_ensemble = int(n_ensemble)
        self._mean = None
        self._members: list[Any] = []
        self._lo = None
        self._hi = None

    # -- การสร้างตัวประมาณค่าแต่ละตัว --------------------------------------
    def _new(self, **extra: Any):
        params = dict(self.hyperparams)
        params.update(extra)
        if self.algo == "RandomForestRegressor":
            from sklearn.ensemble import RandomForestRegressor
            return RandomForestRegressor(**params)
        from xgboost import XGBRegressor
        return XGBRegressor(**params)

    def fit(self, X, y) -> "Surrogate":
        if self.uncertainty_method == "seed_ensemble":
            return self._fit_ensemble(X, y)

        self._mean = self._new()
        self._mean.fit(X, y)
        if self.uncertainty_method == "quantile":
            self._lo = self._new(objective="reg:quantileerror",
                                 quantile_alpha=QUANTILE_LOW)
            self._lo.fit(X, y)
            self._hi = self._new(objective="reg:quantileerror",
                                 quantile_alpha=QUANTILE_HIGH)
            self._hi.fit(X, y)
        return self

    def _fit_ensemble(self, X, y) -> "Surrogate":
        """
        เทรนหลายตัวด้วย seed ต่างกัน แนวคิดเดียวกับ random forest

        🔴 ต้องมีการสุ่มในตัวอัลกอริทึม ไม่งั้นสมาชิกทุกตัวเหมือนกันเป๊ะ
        ------------------------------------------------------------------
        XGBoost เป็นอัลกอริทึมกำหนดแน่นอน การเปลี่ยนแค่ random_state
        ไม่ทำให้ได้ต้นไม้ต่างกัน ถ้าไม่มี subsample หรือ colsample_bytree
        น้อยกว่า 1 ความไม่แน่นอนจะเป็นศูนย์ทุกตัว แล้วกลยุทธ์ uncertainty
        กับ ucb จะกลายเป็นการสุ่ม โดยที่ผลยังออกมาเป็นตัวเลขปกติทุกอย่าง

        จึงตรวจตั้งแต่ตอนเทรน ไม่ใช่ปล่อยให้ไปโผล่เป็นผลการทดลองที่ผิด
        """
        base = int(self.hyperparams.get("random_state", 0))
        self._members = []
        for i in range(max(2, self.n_ensemble)):
            m = self._new(random_state=base + i)
            m.fit(X, y)
            self._members.append(m)
        self._mean = self._members[0]

        # เทียบกับขนาดของค่าที่ทำนาย ไม่ใช่เลขคงที่ เพราะ hist ของ XGBoost
        # ให้ความต่างระดับ 1e-8 ได้แม้สมาชิกเหมือนกันทุกประการ
        # เกณฑ์ที่เล็กเกินไปจะปล่อยให้ความไม่แน่นอนที่ไร้ความหมายผ่านไป
        preds = np.stack([m.predict(X[:200]) for m in self._members])
        spread = float(preds.std(axis=0).max())
        scale = max(float(preds.mean(axis=0).std()), 1.0)
        if spread <= 1e-6 * scale:
            raise SetupError(
                "สมาชิกของ seed ensemble เหมือนกันทุกตัว ค่าความไม่แน่นอน"
                "จะเป็นศูนย์ทั้งหมด\n"
                "  {} ไม่มีการสุ่มภายใน การเปลี่ยน random_state จึงไม่มีผล\n"
                "  ต้องตั้ง subsample หรือ colsample_bytree ให้น้อยกว่า 1 "
                "ใน config/config.yaml ใต้ surrogate.hyperparams\n"
                "  หรือเปลี่ยน surrogate.uncertainty_method เป็น quantile"
                .format(self.algo))
        return self

    def predict(self, X) -> np.ndarray:
        return self.predict_with_uncertainty(X)[0]

    def predict_with_uncertainty(self, X) -> tuple[np.ndarray, np.ndarray]:
        """คืน (ค่าทำนาย, ค่าความไม่แน่นอน) ของทุกแถวใน X"""
        if self._mean is None:
            raise ValueError("ยังไม่ได้เทรนโมเดล")

        if self.uncertainty_method == "tree_spread":
            # คำนวณค่าเฉลี่ยจาก estimators_ เอง เพื่อให้ค่าเฉลี่ยกับส่วน
            # เบี่ยงเบนมาตรฐานมาจากตัวเลขชุดเดียวกันแน่นอน
            per_tree = np.stack([est.predict(X) for est in self._mean.estimators_])
            return per_tree.mean(axis=0), per_tree.std(axis=0)

        if self.uncertainty_method == "seed_ensemble":
            per_member = np.stack([m.predict(X) for m in self._members])
            return per_member.mean(axis=0), per_member.std(axis=0)

        mean = np.asarray(self._mean.predict(X), dtype=np.float64)
        lo = np.asarray(self._lo.predict(X), dtype=np.float64)
        hi = np.asarray(self._hi.predict(X), dtype=np.float64)
        # ควอนไทล์ที่เทรนแยกกันสลับกันได้เมื่อข้อมูลน้อย จึงบังคับไม่ให้ติดลบ
        return mean, np.abs(hi - lo) / 2.0


def build_surrogate(config: Mapping[str, Any]) -> Surrogate:
    """สร้างโมเดล surrogate ตามที่ config กำหนด"""
    scfg = config["surrogate"]
    algo = str(scfg["algo"])
    if algo not in SURROGATE_ALGOS:
        raise SetupError(
            "ไม่รู้จักโมเดล surrogate ชื่อ {!r}\n"
            "  ที่ใช้ได้: {}\n"
            "  แก้ที่ config/config.yaml ใต้ surrogate.algo"
            .format(algo, ", ".join(SURROGATE_ALGOS)))
    method = str(scfg.get("uncertainty_method", "")) or (
        "tree_spread" if algo == "RandomForestRegressor" else "seed_ensemble")
    if method not in UNCERTAINTY_METHODS:
        raise SetupError(
            "ไม่รู้จักวิธีหาค่าความไม่แน่นอนชื่อ {!r}\n"
            "  ที่ใช้ได้: {}\n"
            "  แก้ที่ config/config.yaml ใต้ surrogate.uncertainty_method"
            .format(method, ", ".join(UNCERTAINTY_METHODS)))
    if method == "tree_spread" and algo != "RandomForestRegressor":
        raise SetupError(
            "tree_spread ใช้ได้เฉพาะ RandomForestRegressor เพราะต้องมี "
            "estimators_\n  โมเดลที่ตั้งไว้คือ {}  ให้ใช้ seed_ensemble แทน"
            .format(algo))

    return Surrogate(algo, scfg.get("hyperparams", {}),
                     uncertainty_method=method,
                     n_ensemble=int(scfg.get("n_ensemble", DEFAULT_N_ENSEMBLE)))


def conformal_delta(residuals: Sequence[float], quantile: float) -> float:
    """
    ควอนไทล์แบบ split-conformal ของ residual ด้านเดียว

    ใช้ ceil((n+1) * q) / n แทนควอนไทล์ธรรมดา เพราะเป็นสูตรที่ให้การรับประกัน
    ความครอบคลุมบนข้อมูลจำกัด ควอนไทล์ธรรมดาจะแคบไปเล็กน้อยเสมอเมื่อ n ไม่มาก
    ซึ่งแปลว่าตัดโมเลกุลดีทิ้งผิดบ่อยกว่าที่ประกาศไว้
    """
    arr = np.sort(np.asarray(residuals, dtype=np.float64))
    n = arr.size
    if n == 0:
        raise ValueError("ไม่มี residual ให้คำนวณ delta")
    rank = int(np.ceil((n + 1) * float(quantile)))
    if rank > n:
        # ข้อมูล calibration น้อยเกินกว่าจะรับประกันระดับนี้ได้ ใช้ค่ามากสุดที่มี
        return float(max(arr[-1], 0.0))
    return float(max(arr[rank - 1], 0.0))


def train_surrogate(
    db: Database,
    receptor_id: int,
    config: Mapping[str, Any],
    run_id: int,
    al_round: int = 0,
) -> TrainedSurrogate:
    """
    เทรนโมเดลหนึ่งตัวสำหรับ receptor หนึ่งตัวในรอบ active learning หนึ่งรอบ
    แล้วบันทึกแถวใน models พร้อม provenance ครบถ้วน
    """
    from scipy.stats import spearmanr

    scfg = config["surrogate"]
    rows = _load_training_rows(db, receptor_id)
    min_train = int(scfg["min_train_size"])
    if len(rows) < min_train:
        raise ValueError(
            "ข้อมูลสำหรับเทรนน้อยเกินไป: มี {} ตัว ต้องการอย่างน้อย {} ตัว "
            "(ตั้งไว้ที่ surrogate.min_train_size)".format(len(rows), min_train))

    smiles = [r["smiles"] for r in rows]
    y = np.asarray([float(r["affinity"]) for r in rows], dtype=np.float64)
    X = featurize(smiles, config)

    fit_idx, calib_idx = scaffold_split(
        smiles,
        train_fraction=float(config["analysis"]["calibration_split"]),
        seed=int(config["select"]["random_seed"]),
    )

    hyperparams = dict(scfg["hyperparams"])
    model = build_surrogate(config)
    model.fit(X[fit_idx], y[fit_idx])

    # ---- delta แบบ split-conformal บนชุดที่โมเดลไม่เคยเห็น ----
    y_pred_calib = model.predict(X[calib_idx])
    residuals = y_pred_calib - y[calib_idx]       # บวก = ทำนายแย่กว่าความจริง
    delta = conformal_delta(residuals, float(scfg["conformal_quantile"]))

    # ---- ตัวชี้วัดคุณภาพ วัดบนชุด calibration เช่นกัน ----
    y_true_calib = y[calib_idx]
    rmse = float(np.sqrt(np.mean((y_pred_calib - y_true_calib) ** 2)))
    ss_res = float(np.sum((y_true_calib - y_pred_calib) ** 2))
    ss_tot = float(np.sum((y_true_calib - np.mean(y_true_calib)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan")
    rho = spearmanr(y_true_calib, y_pred_calib).statistic if len(calib_idx) > 2 else float("nan")

    spec = FeatureSpec.from_config(config)
    metrics = {"cv_spearman": float(rho), "cv_rmse": rmse, "cv_r2": r2}

    model_id = db.conn.execute(
        """
        INSERT INTO models (worker_id, run_id, receptor_id, al_round, algo,
                            hyperparams_json, feature_spec_hash, n_train,
                            cv_spearman, cv_rmse, cv_r2, delta_calibration, trained_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (db.worker_id, run_id, receptor_id, al_round, str(scfg["algo"]),
         canonical_json(hyperparams), spec.hash(), len(fit_idx),
         metrics["cv_spearman"], metrics["cv_rmse"], metrics["cv_r2"],
         delta, time.time()),
    ).lastrowid

    return TrainedSurrogate(
        model=model, feature_spec=spec, receptor_id=receptor_id, al_round=al_round,
        n_train=len(fit_idx), delta=delta, calibration_residuals=residuals,
        metrics=metrics, model_id=int(model_id),
    )


# ===========================================================================
# การทำนาย
# ===========================================================================

def predict_and_store(
    db: Database,
    trained: TrainedSurrogate,
    config: Mapping[str, Any],
    structure_ids: Sequence[int] | None = None,
) -> int:
    """
    ทำนายคะแนนของโครงสร้างทุกตัว (หรือเฉพาะที่ระบุ) แล้วบันทึกลง predictions
    คืนจำนวนแถวที่เขียน

    uncertainty = "โมเดลมั่นใจกับโมเลกุลตัวนี้แค่ไหน" ซึ่งสูงเมื่อโมเลกุล
    อยู่นอกบริเวณที่โมเดลเคยเห็นข้อมูลมา แต่ละตระกูลโมเดลหามันคนละวิธี
    รายละเอียดอยู่ที่คลาส Surrogate
    """
    if trained.feature_spec.hash() != FeatureSpec.from_config(config).hash():
        raise ValueError(
            "คุณลักษณะของ config ปัจจุบันไม่ตรงกับตอนเทรนโมเดลนี้ — "
            "ค่าที่ได้จะไม่มีความหมาย ให้เทรนใหม่ก่อน")

    if structure_ids is None:
        rows = db.conn.execute(
            "SELECT id AS structure_id, smiles FROM structures ORDER BY id").fetchall()
    else:
        marks = ",".join("?" * len(structure_ids))
        rows = db.conn.execute(
            "SELECT id AS structure_id, smiles FROM structures "
            "WHERE id IN ({}) ORDER BY id".format(marks),
            list(structure_ids)).fetchall()

    if not rows:
        return 0

    X = featurize([r["smiles"] for r in rows], config)

    mean, std = trained.model.predict_with_uncertainty(X)

    now = time.time()
    payload = [
        (trained.model_id, int(r["structure_id"]), float(mean[i]), float(std[i]), now)
        for i, r in enumerate(rows)
    ]
    with db.transaction():
        db.conn.executemany(
            """
            INSERT OR REPLACE INTO predictions
                (model_id, structure_id, predicted_affinity, uncertainty, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            payload,
        )
    return len(payload)


# ===========================================================================
# CLI
# ===========================================================================

def resolve_receptor_id(db: Database, name: str | None) -> int:
    """หา receptor จากชื่อ ถ้าไม่ระบุและมีตัวเดียวก็ใช้ตัวนั้น"""
    rows = db.conn.execute("SELECT id, name FROM receptors ORDER BY id").fetchall()
    if not rows:
        raise SetupError(
            "ยังไม่มี receptor ในฐานข้อมูล\n"
            "  ขั้นตอนก่อนหน้า: python -m src.cli generate  แล้วตามด้วย enqueue")
    if name is None:
        if len(rows) == 1:
            return int(rows[0]["id"])
        raise SetupError(
            "มี receptor หลายตัวในฐานข้อมูล ต้องระบุว่าจะใช้ตัวไหนด้วย --receptor\n"
            "  ที่มีให้เลือก: {}".format(
                ", ".join(r["name"] for r in rows)))
    for r in rows:
        if r["name"] == name:
            return int(r["id"])
    raise SetupError("ไม่พบ receptor ชื่อ {!r} — ที่มีอยู่: {}".format(
        name, ", ".join(r["name"] for r in rows)))


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="ตอนที่ 6: เทรนโมเดล surrogate แล้วทำนายคะแนนทั้งไลบรารี")
    ap.add_argument("--config", default="config/config.yaml")
    ap.add_argument("--receptor", help="ชื่อ receptor เช่น craf_model")
    ap.add_argument("--al-round", type=int, default=0,
                    help="รอบของ active learning (0 = seed set)")
    ap.add_argument("--no-predict", action="store_true",
                    help="เทรนอย่างเดียว ไม่ต้องทำนายทั้งไลบรารี")
    args = ap.parse_args(argv)

    config = load_config(args.config)
    db = Database(config["paths"]["database"], config=config)
    db.init_schema()

    receptor_id = resolve_receptor_id(db, args.receptor)
    run_id = db.start_run(command="surrogate receptor={} al_round={}".format(
        args.receptor or receptor_id, args.al_round))

    trained = train_surrogate(db, receptor_id=receptor_id, config=config,
                              run_id=run_id, al_round=args.al_round)

    print("=" * 62)
    print("เทรนโมเดล surrogate เสร็จแล้ว")
    print("=" * 62)
    print("  {:<28} {}".format("อัลกอริทึม", config["surrogate"]["algo"]))
    print("  {:<28} {:,}".format("ข้อมูลที่ใช้เทรน", trained.n_train))
    print("  {:<28} {:,}".format("ข้อมูลที่ใช้วัดผล", len(trained.calibration_residuals)))
    print()
    print("  {:<28} {:.3f}".format("Spearman", trained.metrics["cv_spearman"]))
    print("  {:<28} {:.3f} kcal/mol".format("RMSE", trained.metrics["cv_rmse"]))
    print("  {:<28} {:.3f}".format("R²", trained.metrics["cv_r2"]))
    print()
    print("  {:<28} {:.3f} kcal/mol".format("delta (split-conformal)", trained.delta))
    print("    เก็บโมเลกุลไว้ dock ถ้า (ค่าทำนาย - delta) ยังผ่านเกณฑ์")
    print("    ที่ระดับ {:.0%} นี่คือระยะที่ทำให้ตัดโมเลกุลดีทิ้งผิดไม่เกิน {:.0%}".format(
        float(config["surrogate"]["conformal_quantile"]),
        1 - float(config["surrogate"]["conformal_quantile"])))

    if not args.no_predict:
        n = predict_and_store(db, trained, config=config)
        print()
        print("  ทำนายและบันทึกแล้ว {:,} โครงสร้าง".format(n))

    db.finish_run(run_id)
    print()
    print("🔴 ค่าที่ทำนายได้ใช้คัดว่าจะ dock ตัวไหนก่อนเท่านั้น")
    print("   ห้ามนำไปคิด RSPI หรือจัดอันดับผลสุดท้าย (หลักการออกแบบข้อ 4)")
    return 0


if __name__ == "__main__":                                 # pragma: no cover
    sys.exit(main())
