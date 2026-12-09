# -*- coding: utf-8 -*-
"""
uncertainty.py — งบประมาณความไม่แน่นอนของการวัดความจำเพาะ

ทำไมต้องมีโมดูลนี้
---------------------------------------------------------------------------
สมมติฐาน 3.1 ได้ Spearman ρ = +0.196 ช่วงความเชื่อมั่น [−0.101, +0.463]
ซึ่งคร่อมศูนย์ คำถามที่ตามมาทันทีคือ **"ไม่สัมพันธ์จริง หรือวัดไม่แม่นพอ"**
สองคำตอบนี้ต่างกันสิ้นเชิง แต่ค่า ρ ตัวเดียวแยกไม่ออก

โมดูลนี้แยกให้ โดยวัดว่า "ความไม่แน่นอนของการวัด" กินกำลังการทดสอบไปเท่าไร
แล้วตอบสามคำถาม

    1. ความคลาดเคลื่อนมาจากแหล่งไหน และแหล่งละเท่าไร  (error budget)
    2. ถ้าวัดได้แม่นสมบูรณ์ ρ จะเป็นเท่าไร              (disattenuation)
    3. ถ้าจะให้ชุดตรวจ 43–48 สารตัดสินได้ ต้องลด noise ลงเท่าไร

หลักการ — สหสัมพันธ์ถูกกดด้วยความคลาดเคลื่อนของการวัด
---------------------------------------------------------------------------
ถ้า x (RSPI) และ y (ΔpIC50) วัดมาพร้อม noise ที่ไม่สัมพันธ์กับค่าจริง

    ρ_สังเกต  =  ρ_จริง · √(R_x · R_y)

โดย R คือ **reliability** = สัดส่วนความแปรปรวนที่เป็นสัญญาณจริง
(ตำราวัดผล เรียก Spearman's correction for attenuation, 1904)

R วัดได้จากการวัดซ้ำ: R = สหสัมพันธ์ระหว่างการวัดสองครั้งที่เป็นอิสระกัน
ซึ่งโครงงานนี้มีข้อมูลครบอยู่แล้วทั้งสามแหล่ง

แหล่งความไม่แน่นอนทั้งสี่ และข้อมูลที่ใช้ประมาณ
---------------------------------------------------------------------------
    1. docking stochasticity — AutoDock Vina สุ่ม ผลต่างกันทุก seed
       ประมาณจาก: seed_variance.json (mean_sd ของ 5 seed)

    2. receptor conformation — เลือกโครงสร้างผลึกคนละอัน คะแนนคนละเรื่อง
       ประมาณจาก: consistency.json / คะแนนจริงของ vegfr2_4asd vs vegfr2_3wzd

    3. assay noise — IC50 จากต่างห้องปฏิบัติการไม่เท่ากัน
       ประมาณจาก: ค่าในวรรณกรรม σ(pIC50) = 0.68 (Kalliokoski et al. 2013,
       PLoS ONE 8(4):e61007 — วิเคราะห์ข้อมูล IC50 สาธารณะใน ChEMBL)
       🔴 ค่านี้มาจากวรรณกรรม ไม่ได้วัดจากชุดข้อมูลนี้เอง เพราะสารเกือบทุกตัว
       ในชุดตรวจมีการวัดครั้งเดียว (pIC50_spread = 0) จึงประมาณจากตัวเองไม่ได้

    4. surrogate model — RF ทำนายคะแนนแทนการ dock จริง
       ประมาณจาก: ml_benchmark.json (RMSE)
       🔴 รายงานแยก ไม่รวมในงบประมาณหลัก เพราะการจัดอันดับรอบสุดท้ายใช้
       คะแนน docking จริงเท่านั้น (rank_results.load_affinities อ่านตาราง
       scores ไม่อ่าน predictions) surrogate จึงมีผลต่อ "เลือกตัวไหนมา dock"
       ไม่ใช่ "คะแนนที่เอาไปจัดอันดับ" ถ้าเอามารวมจะนับซ้ำ

ทำไมต้องจำลอง ไม่ใช่แทนสูตรตรง ๆ
---------------------------------------------------------------------------
noise เกิดกับคะแนน affinity (kcal/mol) แต่ RSPI คำนวณจาก **เปอร์เซ็นไทล์**
ซึ่งเป็นการแปลงไม่เชิงเส้นที่ขึ้นกับชุดสารอ้างอิงทั้งชุด สูตรปิดจึงไม่มี
โมดูลนี้ใส่ noise ลงที่คะแนน affinity แล้วเดินผ่านท่อเดิมทั้งท่อ
(เปอร์เซ็นไทล์ → RSPI → Spearman) ตามที่ขั้นจัดอันดับทำจริง
และ **ใส่ noise ให้ชุดสารอ้างอิงด้วย** เพราะในความจริงชุดอ้างอิงก็ dock
ด้วย Vina ตัวเดียวกัน ถ้าใส่เฉพาะสารชุดตรวจ จะประเมิน noise ต่ำกว่าจริง

ใช้งาน
---------------------------------------------------------------------------
    python -m src.cli uncertainty            # ต้องรัน evaluate ได้ก่อน
    python -m src.cli uncertainty --rounds 2000
"""

from __future__ import annotations

import argparse
import bisect
import json
import math
import random
import statistics
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from .errors import SetupError

DEFAULT_OUT = "data/processed/uncertainty.json"
DEFAULT_SEED_VARIANCE = "data/processed/seed_variance.json"
DEFAULT_ML_BENCHMARK = "data/processed/ml_benchmark.json"

#: ค่าความแปรปรวนของ IC50 สาธารณะจากวรรณกรรม — ใช้เมื่อ config ไม่ได้กำหนด
#:
#: Kalliokoski T, Kramer C, Vulpetti A, Gedeck P (2013)
#: "Comparability of Mixed IC50 Data – A Statistical Analysis"
#: PLoS ONE 8(4):e61007 — รายงาน σ(pIC50) = 0.68 สำหรับข้อมูล IC50
#: แบบรวมหลายแหล่งใน ChEMBL (ส่วนข้อมูลภายในห้องเดียวกันได้ 0.17–0.22)
LITERATURE_ASSAY_SIGMA = 0.68

#: ระดับนัยสำคัญและกำลังที่ใช้ในตารางสรุป
ALPHA = 0.05
TARGET_POWER = 0.80


# ===========================================================================
# สถิติพื้นฐาน — แยกเป็นฟังก์ชันล้วนเพื่อให้เทสต์ได้โดยไม่ต้องมีฐานข้อมูล
# ===========================================================================

def reliability_from_noise(observed_sd: float, noise_sd: float) -> float:
    """
    reliability จากความแปรปรวนที่สังเกตได้ และขนาดของ noise

        R = (SD_สังเกต² − SD_noise²) / SD_สังเกต²

    คือสัดส่วนของความแปรปรวนที่เป็นสัญญาณจริง ตัดไม่ให้ต่ำกว่า 0
    """
    if observed_sd <= 0:
        raise ValueError("SD ที่สังเกตได้ต้องมากกว่า 0")
    r = 1.0 - (noise_sd / observed_sd) ** 2
    return max(0.0, min(1.0, r))


def noise_from_reliability(observed_sd: float, reliability: float) -> float:
    """
    ย้อนกลับ — ขนาดของ noise ที่ทำให้ได้ reliability เท่านี้

    ใช้กับ "การเปลี่ยนโครงสร้างโปรตีน" ซึ่งเราไม่รู้ขนาด noise โดยตรง
    แต่รู้สหสัมพันธ์ระหว่างสองโครงสร้าง ซึ่งคือ reliability ถ้าถือว่า
    สองโครงสร้างเป็นการวัดสิ่งเดียวกันสองครั้งอย่างเท่าเทียมกัน

    🔴 ข้อสมมติที่ต้องเขียนกำกับในเล่ม — 4ASD กับ 3WZD มี SD ไม่เท่ากัน
    (0.997 เทียบ 0.594) จึงไม่ใช่การวัดซ้ำแบบขนานเต็มรูป ค่าที่ได้จึงเป็น
    "สัดส่วนความแปรปรวนร่วม" ซึ่งเป็นขอบเขตบนของความสามารถทำซ้ำ
    ไม่ใช่ reliability ตามนิยามเคร่งครัด
    """
    if not 0.0 < reliability <= 1.0:
        raise ValueError("reliability ต้องอยู่ในช่วง (0, 1]")
    return observed_sd * math.sqrt(1.0 - reliability)


def disattenuate(rho_observed: float, r_x: float, r_y: float) -> float:
    """
    ρ ที่ควรได้ถ้าวัดได้แม่นสมบูรณ์ — Spearman's correction for attenuation

        ρ_จริง = ρ_สังเกต / √(R_x · R_y)

    🔴 ค่านี้เป็น "ค่าประมาณ" ที่มีความไม่แน่นอนสูงกว่า ρ_สังเกต เสมอ
    เพราะหารด้วยค่าที่ประมาณมาอีกสองตัว ห้ามนำไปรายงานแทนผลการทดสอบหลัก
    และห้ามใช้อ้างว่าสมมติฐานผ่าน
    """
    if r_x <= 0 or r_y <= 0:
        return float("nan")
    denom = math.sqrt(r_x * r_y)
    return rho_observed / denom


def attenuate(rho_true: float, r_x: float, r_y: float) -> float:
    """ทิศกลับของ disattenuate — ρ ที่จะสังเกตได้เมื่อ reliability เท่านี้"""
    return rho_true * math.sqrt(max(0.0, r_x) * max(0.0, r_y))


def _z_alpha(alpha: float = ALPHA) -> float:
    from scipy.stats import norm
    return float(norm.ppf(1.0 - alpha / 2.0))


def required_n(
    rho: float, power: float = TARGET_POWER, alpha: float = ALPHA
) -> float:
    """
    จำนวนสารที่ต้องมี เพื่อให้จับ ρ ขนาดนี้ได้ด้วยกำลังที่กำหนด

    ใช้การแปลง Fisher z:  n = (z_α/2 + z_power)² / atanh(ρ)² + 3
    """
    from scipy.stats import norm

    r = min(abs(rho), 0.999)
    if r == 0.0:
        return float("inf")
    z = math.atanh(r)
    return (_z_alpha(alpha) + float(norm.ppf(power))) ** 2 / z ** 2 + 3.0


def power_at(rho: float, n: int, alpha: float = ALPHA) -> float:
    """กำลังการทดสอบที่ n นี้ ถ้าค่าจริงคือ ρ"""
    from scipy.stats import norm

    if n <= 3:
        return float("nan")
    r = min(abs(rho), 0.999)
    z = math.atanh(r) * math.sqrt(n - 3)
    return float(1.0 - norm.cdf(_z_alpha(alpha) - z))


def detectable_rho(n: int, alpha: float = ALPHA) -> float:
    """ρ ที่เล็กที่สุดที่ยังมีนัยสำคัญที่ n นี้ (ขอบของช่วงความเชื่อมั่น)"""
    if n <= 3:
        return float("nan")
    return math.tanh(_z_alpha(alpha) / math.sqrt(n - 3))


# ===========================================================================
# เปอร์เซ็นไทล์ — ทำซ้ำของ rank.to_percentiles เพื่อไม่ import วนกลับ
# ===========================================================================

def _to_percentiles(
    scores: Sequence[float], reference: Sequence[float]
) -> list[float]:
    ref = sorted(reference)
    n = len(ref)
    if n == 0:
        raise ValueError("ชุดสารอ้างอิงว่าง")
    out = []
    for s in scores:
        lo = bisect.bisect_left(ref, s)
        hi = bisect.bisect_right(ref, s)
        out.append(100.0 * ((n - hi) + 0.5 * (hi - lo)) / n)
    return out


# ===========================================================================
# การจำลอง — เดินผ่านท่อเดิมทั้งท่อ
# ===========================================================================

@dataclass
class ScoreSet:
    """คะแนน affinity ที่ต้องมีเพื่อจำลองซ้ำได้ครบท่อ"""
    affinity_craf: list[float]
    affinity_vegfr2: list[float]
    reference_craf: list[float]
    reference_vegfr2: list[float]
    delta_pIC50: list[float]


def rspi_from_affinities(
    scores: ScoreSet,
    aff_craf: Sequence[float] | None = None,
    aff_vegfr2: Sequence[float] | None = None,
    ref_craf: Sequence[float] | None = None,
    ref_vegfr2: Sequence[float] | None = None,
) -> list[float]:
    """คำนวณ RSPI จากคะแนน affinity ผ่านเปอร์เซ็นไทล์ เหมือนขั้นจัดอันดับ"""
    pc = _to_percentiles(
        aff_craf if aff_craf is not None else scores.affinity_craf,
        ref_craf if ref_craf is not None else scores.reference_craf)
    pv = _to_percentiles(
        aff_vegfr2 if aff_vegfr2 is not None else scores.affinity_vegfr2,
        ref_vegfr2 if ref_vegfr2 is not None else scores.reference_vegfr2)
    return [c - v for c, v in zip(pc, pv)]


def _spearman(xs: Sequence[float], ys: Sequence[float]) -> float:
    from scipy.stats import spearmanr
    if len(xs) < 3:
        return float("nan")
    return float(spearmanr(list(xs), list(ys)).statistic)


def simulate_rspi_reliability(
    scores: ScoreSet,
    sigma_craf: float,
    sigma_vegfr2: float,
    rounds: int,
    seed: int,
) -> float:
    """
    reliability ของ RSPI ภายใต้ noise ขนาดนี้ — วัดจากการวัดซ้ำสองครั้ง

    สร้าง RSPI สองชุดที่มี noise อิสระกัน แล้วหาสหสัมพันธ์
    ค่านี้คือนิยามของ reliability โดยตรง (test–retest)

    ถ้า σ ทั้งสองเป็น 0 คืน 1.0 ทันที ไม่ต้องจำลอง
    """
    if sigma_craf <= 0 and sigma_vegfr2 <= 0:
        return 1.0
    rng = random.Random(seed)

    def replicate() -> list[float]:
        return rspi_from_affinities(
            scores,
            [a + rng.gauss(0.0, sigma_craf) for a in scores.affinity_craf],
            [a + rng.gauss(0.0, sigma_vegfr2) for a in scores.affinity_vegfr2],
            [a + rng.gauss(0.0, sigma_craf) for a in scores.reference_craf],
            [a + rng.gauss(0.0, sigma_vegfr2) for a in scores.reference_vegfr2],
        )

    vals = []
    for _ in range(max(1, rounds)):
        r = _spearman(replicate(), replicate())
        if r == r:
            vals.append(r)
    if not vals:
        return float("nan")
    return max(0.0, min(1.0, statistics.mean(vals)))


# ===========================================================================
# งบประมาณ
# ===========================================================================

@dataclass
class NoiseSource:
    """แหล่งความไม่แน่นอนหนึ่งแหล่ง"""
    name: str
    label: str
    sigma_craf: float
    sigma_vegfr2: float
    evidence: str
    in_budget: bool = True
    reliability_rspi: float | None = None
    variance_share: float | None = None


@dataclass
class UncertaintyBudget:
    n: int = 0
    rho_observed: float = float("nan")
    rho_observed_lo: float = float("nan")
    rho_observed_hi: float = float("nan")
    sources: list[NoiseSource] = field(default_factory=list)
    reliability_score: float = float("nan")      # R_x รวมทุกแหล่งในงบ
    reliability_activity: float = float("nan")   # R_y จาก assay noise
    assay_sigma: float = LITERATURE_ASSAY_SIGMA
    sd_delta_pIC50: float = float("nan")
    rho_true: float = float("nan")
    rho_true_lo: float = float("nan")
    rho_true_hi: float = float("nan")
    scenarios: list[dict[str, Any]] = field(default_factory=list)
    n_public_ceiling: int = 0
    n_public_per_target: list[int] = field(default_factory=list)
    detectable_at_n: float = float("nan")
    reliability_needed: float = float("nan")
    confounder: list[ConfounderRow] = field(default_factory=list)
    heavy_atom_rho_craf: float = float("nan")
    heavy_atom_rho_vegfr2: float = float("nan")
    notes: list[str] = field(default_factory=list)


def build_budget(
    scores: ScoreSet,
    sources: Sequence[NoiseSource],
    rho_observed: float,
    rho_ci: tuple[float, float],
    assay_sigma: float,
    rounds: int,
    seed: int,
) -> UncertaintyBudget:
    """ประกอบงบประมาณทั้งหมด — ส่วนที่ตัดสินใจทุกอย่าง อยู่ที่นี่ที่เดียว"""
    b = UncertaintyBudget()
    b.n = len(scores.affinity_craf)
    b.rho_observed = rho_observed
    b.rho_observed_lo, b.rho_observed_hi = rho_ci
    b.assay_sigma = assay_sigma
    b.sd_delta_pIC50 = statistics.stdev(scores.delta_pIC50)

    # --- ฝั่งฤทธิ์จริง (y) ---
    # ΔpIC50 = ผลต่างของสองการวัด noise จึงคูณ √2
    sigma_delta = assay_sigma * math.sqrt(2.0)
    b.reliability_activity = reliability_from_noise(b.sd_delta_pIC50,
                                                    sigma_delta)

    # --- ฝั่งคะแนน (x) ---
    in_budget = [s for s in sources if s.in_budget]
    total_var = sum(s.sigma_craf ** 2 + s.sigma_vegfr2 ** 2
                    for s in in_budget)
    for i, s in enumerate(sources):
        s.reliability_rspi = simulate_rspi_reliability(
            scores, s.sigma_craf, s.sigma_vegfr2, rounds, seed + i)
        if s.in_budget and total_var > 0:
            s.variance_share = (s.sigma_craf ** 2 + s.sigma_vegfr2 ** 2) \
                               / total_var
    b.sources = list(sources)

    # noise ของทุกแหล่งรวมกัน — บวกกันในหน่วยความแปรปรวน
    combined_craf = math.sqrt(sum(s.sigma_craf ** 2 for s in in_budget))
    combined_vegfr2 = math.sqrt(sum(s.sigma_vegfr2 ** 2 for s in in_budget))
    b.reliability_score = simulate_rspi_reliability(
        scores, combined_craf, combined_vegfr2, rounds, seed + 100)

    # --- แก้การกด แล้วทำสถานการณ์เทียบ ---
    b.rho_true = disattenuate(b.rho_observed, b.reliability_score,
                              b.reliability_activity)
    b.rho_true_lo = disattenuate(b.rho_observed_lo, b.reliability_score,
                                 b.reliability_activity)
    b.rho_true_hi = disattenuate(b.rho_observed_hi, b.reliability_score,
                                 b.reliability_activity)

    def scenario(name: str, r_x: float, r_y: float) -> dict[str, Any]:
        rho = attenuate(b.rho_true, r_x, r_y)
        return {
            "name": name,
            "reliability_score": r_x,
            "reliability_activity": r_y,
            "rho": rho,
            "required_n": required_n(rho),
            "power_at_n": power_at(rho, b.n),
        }

    b.scenarios.append(scenario("ตามที่วัดได้จริง (มี noise ทุกแหล่ง)",
                                b.reliability_score, b.reliability_activity))
    for s in in_budget:
        # ตัดแหล่งนี้ออกแหล่งเดียว — noise ที่เหลือคือแหล่งอื่นรวมกัน
        rest = [o for o in in_budget if o.name != s.name]
        rc = math.sqrt(sum(o.sigma_craf ** 2 for o in rest))
        rv = math.sqrt(sum(o.sigma_vegfr2 ** 2 for o in rest))
        # seed เดียวกันทุกสถานการณ์โดยเจตนา (common random numbers)
        # เพื่อให้ผลต่างระหว่างสถานการณ์มาจาก sigma ที่ตัดออก ไม่ใช่จาก
        # การสุ่มคนละชุด — ค่าสัมบูรณ์ของแต่ละแถวจึงยังมีความคลาดเคลื่อน
        # ของ Monte Carlo อยู่ แต่การเปรียบเทียบระหว่างแถวเชื่อถือได้กว่า
        r_x = simulate_rspi_reliability(scores, rc, rv, rounds, seed + 200)
        b.scenarios.append(scenario(
            "ถ้าตัด {} ออก".format(s.label), r_x, b.reliability_activity))
    b.scenarios.append(scenario("ถ้าคะแนน docking ไม่มี noise เลย",
                                1.0, b.reliability_activity))
    b.scenarios.append(scenario("ถ้าฤทธิ์ที่วัดไม่มี noise เลย",
                                b.reliability_score, 1.0))
    b.scenarios.append(scenario("ถ้าวัดได้แม่นสมบูรณ์ทั้งสองฝั่ง", 1.0, 1.0))

    # --- ต้องแม่นแค่ไหนจึงจะตัดสินได้ด้วย n ที่มี ---
    b.detectable_at_n = detectable_rho(b.n)
    if b.rho_true and b.rho_true == b.rho_true and b.rho_true != 0:
        b.reliability_needed = min(
            1.0, (b.detectable_at_n / b.rho_true) ** 2)

    return b


# ===========================================================================
# การอ่านขนาด noise จากไฟล์ผลที่มีอยู่แล้ว
# ===========================================================================

def read_seed_sigma(path: str | Path) -> dict[str, float]:
    """mean_sd ของแต่ละ receptor จาก seed_variance.json"""
    p = Path(path)
    if not p.exists():
        raise SetupError(
            "ไม่พบ {}\n  รันก่อนด้วย: python -m src.cli seed-variance".format(p))
    with open(p, encoding="utf-8") as fh:
        data = json.load(fh)
    out = {}
    for row in data.get("receptors", []):
        sd = row.get("mean_sd")
        if sd is not None:
            out[str(row["receptor"])] = float(sd)
    if not out:
        raise SetupError("{} ไม่มี mean_sd ของ receptor ใดเลย".format(p))
    return out


def read_surrogate_rmse(path: str | Path) -> float | None:
    """RMSE ที่ดีที่สุดจาก ml_benchmark.json — ใช้รายงานประกอบ"""
    p = Path(path)
    if not p.exists():
        return None
    with open(p, encoding="utf-8") as fh:
        data = json.load(fh)
    vals = [r["metrics"]["rmse"]["value"] for r in data.get("results", [])
            if "metrics" in r and "rmse" in r["metrics"]]
    return min(vals) if vals else None


def public_data_ceiling(
    paths: Sequence[str | Path]
) -> tuple[int, list[int]]:
    """
    เพดานของข้อมูลสาธารณะ — สารที่มี IC50 **ครบทุกเป้าหมาย** มีกี่ตัว

    🔴 ตัวเลขนี้คือข้อจำกัดที่ขยับไม่ได้ของโครงงาน และต้องคำนวณจากไฟล์จริง
    ไม่ใช่พิมพ์ลงในโค้ด เพราะถ้า ChEMBL รุ่นใหม่มีข้อมูลเพิ่ม ตัวเลขต้องขยับตาม
    แล้วข้อสรุปในบทอภิปรายจะต้องเขียนใหม่ด้วย

    คืน (จำนวนที่มีครบทุกเป้าหมาย, จำนวนของแต่ละเป้าหมายตามลำดับที่ส่งมา)
    """
    import csv

    sets: list[set[str]] = []
    for path in paths:
        p = Path(path)
        if not p.exists():
            raise SetupError(
                "ไม่พบ {}\n  รันก่อนด้วย: python -m src.cli etl-chembl".format(p))
        with open(p, newline="", encoding="utf-8-sig") as fh:
            sets.append({r["inchikey"] for r in csv.DictReader(fh)
                         if r.get("inchikey")})
    if not sets:
        raise SetupError("ไม่ได้ระบุไฟล์ IC50 ของเป้าหมายใดเลย")
    shared = set(sets[0])
    for s in sets[1:]:
        shared &= s
    return len(shared), [len(s) for s in sets]


def structure_shared_variance(
    scores_a: Mapping[str, float], scores_b: Mapping[str, float]
) -> tuple[float, float, int]:
    """
    สัดส่วนความแปรปรวนร่วมระหว่างสองโครงสร้างของเป้าหมายเดียวกัน

    คืน (r², SD ของโครงสร้างที่ใช้จริง, จำนวนโมเลกุลที่มีทั้งสอง)
    ใช้ Pearson เพราะต้องแปลงเป็นหน่วยความแปรปรวนต่อ
    """
    from scipy.stats import pearsonr

    shared = [k for k in scores_a if k in scores_b]
    if len(shared) < 10:
        raise SetupError(
            "มีโมเลกุลที่ dock ทั้งสองโครงสร้างเพียง {} ตัว "
            "ประมาณความไม่แน่นอนจากการเลือกโครงสร้างไม่ได้".format(len(shared)))
    a = [scores_a[k] for k in shared]
    b = [scores_b[k] for k in shared]
    r = float(pearsonr(a, b).statistic)
    return max(0.0, r), statistics.stdev(a), len(shared)


# ===========================================================================
# ตัวกวน — ขนาดโมเลกุล
# ===========================================================================

def residualise(values: Sequence[float], on: Sequence[float]) -> list[float]:
    """
    เศษเหลือของ values หลังถอดส่วนที่อธิบายได้ด้วย on ออก (least squares)

    ใช้ถอด "ขนาดโมเลกุล" ออกจากเปอร์เซ็นไทล์ เพื่อดูว่าสัญญาณที่เหลือ
    เป็นสัญญาณเฉพาะเป้าหมายจริงไหม หรือเป็นแค่ "โมเลกุลใหญ่ได้คะแนนดี"
    """
    n = len(values)
    if n != len(on):
        raise ValueError("สองชุดต้องยาวเท่ากัน")
    if n < 3:
        raise ValueError("ต้องมีอย่างน้อย 3 จุด")
    mx = statistics.fmean(on)
    my = statistics.fmean(values)
    sxx = sum((x - mx) ** 2 for x in on)
    if sxx == 0:
        return [y - my for y in values]
    slope = sum((x - mx) * (y - my) for x, y in zip(on, values)) / sxx
    intercept = my - slope * mx
    return [y - (intercept + slope * x) for x, y in zip(on, values)]


@dataclass
class ConfounderRow:
    """สหสัมพันธ์หนึ่งคู่ ก่อนและหลังถอดขนาดโมเลกุลออก"""
    name: str
    label: str
    rho: float
    lo: float
    hi: float
    rho_size_corrected: float
    lo_size_corrected: float
    hi_size_corrected: float

    @property
    def excludes_zero(self) -> bool:
        return self.lo == self.lo and self.lo * self.hi > 0


def _split_rows(
    rows: Sequence[tuple[float, ...]],
) -> tuple[list[list[float]], list[float], list[float]]:
    """แยกแถว (x..., y, heavy_atoms) ออกเป็นคอลัมน์"""
    ha = [r[-1] for r in rows]
    ys = [r[-2] for r in rows]
    cols = [list(col) for col in zip(*[r[:-2] for r in rows])]
    return cols, ys, ha


def _combine(cols: Sequence[Sequence[float]]) -> list[float]:
    """คอลัมน์เดียวใช้ตรง ๆ สองคอลัมน์คือผลต่าง (RSPI)"""
    if len(cols) == 1:
        return list(cols[0])
    return [a - b for a, b in zip(cols[0], cols[1])]


def _spearman_rows(rows: Sequence[tuple[float, ...]]) -> float:
    from .evaluate import spearman

    cols, ys, _ = _split_rows(rows)
    return spearman(list(zip(_combine(cols), ys)))


def _spearman_rows_size_corrected(rows: Sequence[tuple[float, ...]]) -> float:
    """
    หักขนาดโมเลกุลออก *ภายใน* แต่ละรอบ bootstrap

    🔴 ถ้าหัก residual ครั้งเดียวข้างนอกแล้วค่อยสุ่ม ความไม่แน่นอนของ
    การ fit เส้นถดถอยจะหายไปจากช่วงความเชื่อมั่น ทำให้ช่วงแคบเกินจริง
    """
    from .evaluate import spearman

    cols, ys, ha = _split_rows(rows)
    resid = [residualise(col, ha) for col in cols]
    return spearman(list(zip(_combine(resid), ys)))


def analyse_size_confounder(
    percentile_craf: Sequence[float],
    percentile_vegfr2: Sequence[float],
    pic50_craf: Sequence[float],
    pic50_vegfr2: Sequence[float],
    heavy_atoms: Sequence[float],
    rounds: int,
    seed: int,
) -> list[ConfounderRow]:
    """
    คะแนน docking ทำนายเป้าหมายของตัวเอง หรือทำนาย "ขนาดโมเลกุล"

    🔴 นี่เป็นการวิเคราะห์หลังเห็นผล (post-hoc) ต้องรายงานเป็น
    exploratory diagnostic เท่านั้น ห้ามใช้อ้างว่าสมมติฐาน 3.1 ผ่าน
    ผลการทดสอบหลักยังเป็นค่าที่ evaluate รายงานไว้ตามเดิม

    แถว "ข้ามเป้าหมาย" คือหัวใจ — ถ้าเปอร์เซ็นไทล์ C-RAF ทำนายฤทธิ์ของ
    VEGFR2 ได้พอ ๆ กับของ C-RAF เอง แปลว่าคะแนนไม่ได้วัดความจำเพาะ
    """
    from .evaluate import bootstrap_ci, spearman

    delta = [a - b for a, b in zip(pic50_craf, pic50_vegfr2)]
    ha = list(heavy_atoms)

    specs = [
        ("craf_on_target", "เปอร์เซ็นไทล์ C-RAF ↔ pIC50(C-RAF)",
         (percentile_craf,), pic50_craf),
        ("vegfr2_on_target", "เปอร์เซ็นไทล์ VEGFR2 ↔ pIC50(VEGFR2)",
         (percentile_vegfr2,), pic50_vegfr2),
        ("craf_cross_talk", "เปอร์เซ็นไทล์ C-RAF ↔ pIC50(VEGFR2) [ข้ามเป้า]",
         (percentile_craf,), pic50_vegfr2),
        ("vegfr2_cross_talk", "เปอร์เซ็นไทล์ VEGFR2 ↔ pIC50(C-RAF) [ข้ามเป้า]",
         (percentile_vegfr2,), pic50_craf),
        ("rspi_vs_delta", "RSPI ↔ ΔpIC50",
         (percentile_craf, percentile_vegfr2), delta),
    ]

    out: list[ConfounderRow] = []
    for i, (name, label, x_cols, y) in enumerate(specs):
        rows = [tuple(col[j] for col in x_cols) + (y[j], ha[j])
                for j in range(len(y))]
        raw = bootstrap_ci(rows, _spearman_rows, rounds, seed + i)
        adj = bootstrap_ci(rows, _spearman_rows_size_corrected, rounds,
                           seed + 50 + i)
        out.append(ConfounderRow(
            name=name, label=label,
            rho=raw.value, lo=raw.lo, hi=raw.hi,
            rho_size_corrected=adj.value,
            lo_size_corrected=adj.lo, hi_size_corrected=adj.hi))
    return out


# ===========================================================================
# รายงาน
# ===========================================================================

def format_budget(b: UncertaintyBudget) -> str:
    L = ["=" * 78,
         "งบประมาณความไม่แน่นอน — ทำไมสมมติฐาน 3.1 จึงตัดสินไม่ได้",
         "=" * 78, ""]
    L.append("ชุดตรวจ n = {} สาร".format(b.n))
    L.append("ρ ที่วัดได้ = {:+.3f}  ช่วงความเชื่อมั่น [{:+.3f}, {:+.3f}]"
             .format(b.rho_observed, b.rho_observed_lo, b.rho_observed_hi))
    L.append("")
    L.append("-" * 78)
    L.append("1. แหล่งความคลาดเคลื่อน")
    L.append("-" * 78)
    L.append("")
    L.append("  {:<26}{:>9}{:>9}{:>12}{:>11}".format(
        "แหล่ง", "σ C-RAF", "σ VEGFR2", "สัดส่วน", "R ของ RSPI"))
    for s in b.sources:
        share = ("{:>11.1%}".format(s.variance_share)
                 if s.variance_share is not None else "{:>11}".format("(แยก)"))
        L.append("  {:<26}{:>9.3f}{:>9.3f}{}{:>11.3f}".format(
            s.label, s.sigma_craf, s.sigma_vegfr2, share,
            s.reliability_rspi if s.reliability_rspi is not None
            else float("nan")))
    L.append("")
    for s in b.sources:
        L.append("    {} — {}".format(s.label, s.evidence))
    L.append("")
    L.append("  reliability ของคะแนน (R_x, ทุกแหล่งในงบรวมกัน) = {:.3f}"
             .format(b.reliability_score))
    L.append("  reliability ของฤทธิ์ที่วัด (R_y, σ_assay = {:.2f}) = {:.3f}"
             .format(b.assay_sigma, b.reliability_activity))
    L.append("      SD ของ ΔpIC50 ที่สังเกตได้ = {:.3f}".format(
        b.sd_delta_pIC50))
    L.append("")
    L.append("-" * 78)
    L.append("2. ρ ที่ควรได้ถ้าวัดได้แม่นสมบูรณ์")
    L.append("-" * 78)
    L.append("")
    L.append("  ρ_จริง ≈ {:+.3f}   (ช่วง [{:+.3f}, {:+.3f}] จากช่วงของ ρ ที่วัดได้)"
             .format(b.rho_true, b.rho_true_lo, b.rho_true_hi))
    L.append("")
    L.append("  🔴 ค่านี้เป็นค่าประมาณที่มีความไม่แน่นอนสูง ห้ามรายงานแทนผลหลัก")
    L.append("     และห้ามใช้อ้างว่าสมมติฐาน 3.1 ผ่าน")
    L.append("")
    L.append("-" * 78)
    L.append("3. ถ้าลด noise ได้ จะต้องใช้สารกี่ตัว")
    L.append("-" * 78)
    L.append("")
    L.append("  {:<42}{:>9}{:>9}{:>10}".format(
        "สถานการณ์", "ρ", "ต้องมี n", "กำลัง@{}".format(b.n)))
    for s in b.scenarios:
        n_req = s["required_n"]
        L.append("  {:<42}{:>+9.3f}{:>9.0f}{:>10.2f}".format(
            s["name"], s["rho"],
            n_req if n_req == n_req and n_req != float("inf") else -1,
            s["power_at_n"]))
    L.append("")
    if b.n_public_ceiling:
        L.append("  เพดานของข้อมูลสาธารณะ: {} สารที่มี IC50 ครบทุกเป้าหมาย "
                 "(แต่ละเป้าหมายมี {})".format(
                     b.n_public_ceiling,
                     " / ".join(str(x) for x in b.n_public_per_target)))
    L.append("  ρ ที่เล็กที่สุดที่ยังมีนัยสำคัญที่ n = {}: {:.3f}".format(
        b.n, b.detectable_at_n))
    L.append("  reliability รวม (R_x·R_y) ที่ต้องมีจึงจะตัดสินได้ด้วย n นี้: "
             "{:.3f}".format(b.reliability_needed))
    L.append("  reliability รวมที่มีอยู่จริง: {:.3f}".format(
        b.reliability_score * b.reliability_activity))
    L.append("")
    if b.confounder:
        L.append("-" * 78)
        L.append("4. คะแนน docking ทำนายเป้าหมายของตัวเอง หรือทำนายขนาดโมเลกุล")
        L.append("   (post-hoc / exploratory — ไม่ใช่ผลการทดสอบหลัก)")
        L.append("-" * 78)
        L.append("")
        L.append("  {:<44}{:>15}{:>15}".format(
            "ความสัมพันธ์", "ρ", "ถอดขนาดออก"))
        for row in b.confounder:
            mark = " *" if row.excludes_zero else "  "
            L.append("  {:<44}{:>+13.3f}{}{:>+13.3f}".format(
                row.label, row.rho, mark, row.rho_size_corrected))
        L.append("")
        L.append("    * = ช่วงความเชื่อมั่นไม่คร่อมศูนย์")
        L.append("    เปอร์เซ็นไทล์ ↔ จำนวนอะตอมหนัก: "
                 "C-RAF {:+.3f} · VEGFR2 {:+.3f}".format(
                     b.heavy_atom_rho_craf, b.heavy_atom_rho_vegfr2))
        L.append("")

    if b.notes:
        L.append("-" * 78)
        L.append("ข้อควรระวัง")
        L.append("-" * 78)
        for note in b.notes:
            L.append("  - {}".format(note))
        L.append("")
    L.append("=" * 78)
    return "\n".join(L)


def write_budget(b: UncertaintyBudget, path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as fh:
        json.dump(asdict(b), fh, ensure_ascii=False, indent=2)
    return p


# ===========================================================================
# CLI
# ===========================================================================

def main(argv: Sequence[str] | None = None) -> int:
    from .db import Database, load_config
    from .evaluate import (bootstrap_ci, load_scored_validation,
                           read_validation_csv, spearman)
    from .rank_results import _receptor_for_target, load_affinities

    ap = argparse.ArgumentParser(
        prog="python -m src.cli uncertainty",
        description="งบประมาณความไม่แน่นอนของการวัดความจำเพาะ")
    ap.add_argument("--config", default="config/config.yaml")
    ap.add_argument("--validation", default="data/processed/validation_set.csv")
    ap.add_argument("--seed-variance", default=DEFAULT_SEED_VARIANCE)
    ap.add_argument("--ml-benchmark", default=DEFAULT_ML_BENCHMARK)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--ic50", nargs="*", default=None,
                    help="ไฟล์ IC50 ของแต่ละเป้าหมาย ใช้นับเพดานข้อมูลสาธารณะ")
    ap.add_argument("--rounds", type=int, default=400,
                    help="จำนวนรอบจำลองต่อแหล่ง (ค่าตั้งต้น 400)")
    ap.add_argument("--all-compounds", action="store_true",
                    help="ใช้สารทุกตัว ไม่เฉพาะที่ข้อมูลไม่ขัดกันเอง")
    args = ap.parse_args(list(argv) if argv is not None else None)

    config = load_config(args.config)
    acfg = config["analysis"]
    seed = int(acfg["random_seed"])
    ucfg = acfg.get("uncertainty", {}) or {}
    assay_sigma = float(ucfg.get("assay_sigma_pic50", LITERATURE_ASSAY_SIGMA))

    db = Database(config["paths"]["database"], config=config)
    try:
        rows = read_validation_csv(args.validation)
        craf_name = _receptor_for_target(config, "CRAF")
        vegfr2_name = _receptor_for_target(config, "VEGFR2")
        scored = load_scored_validation(db, config, rows,
                                        craf_name, vegfr2_name)
        use = [r for r in scored
               if r["strict"] or args.all_compounds]
        if len(use) < 10:
            raise SetupError(
                "ชุดตรวจเหลือ {} สาร น้อยเกินกว่าจะทำงบประมาณ".format(len(use)))

        craf_all = load_affinities(db, craf_name)
        vegfr2_all = load_affinities(db, vegfr2_name)
        scores = ScoreSet(
            affinity_craf=[float(r["affinity_craf"]) for r in use],
            affinity_vegfr2=[float(r["affinity_vegfr2"]) for r in use],
            reference_craf=[v["affinity"] for v in craf_all.values()
                            if v["source"] == "reference"],
            reference_vegfr2=[v["affinity"] for v in vegfr2_all.values()
                              if v["source"] == "reference"],
            delta_pIC50=[float(r["delta_pIC50"]) for r in use],
        )

        # ρ ที่วัดได้ พร้อมช่วงความเชื่อมั่น — คำนวณด้วยทางเดียวกับ evaluate
        pairs = [(r["rspi"], r["delta_pIC50"]) for r in use]
        iv = bootstrap_ci(pairs, spearman, int(acfg["bootstrap_rounds"]), seed)

        # --- แหล่ง 1: ความสุ่มของ docking ---
        seed_sigma = read_seed_sigma(args.seed_variance)
        sig_c = seed_sigma.get(craf_name)
        sig_v = seed_sigma.get(vegfr2_name)
        if sig_c is None or sig_v is None:
            raise SetupError(
                "seed_variance.json ไม่มีผลของ {} หรือ {}\n"
                "  รันก่อนด้วย: python -m src.cli seed-variance --enqueue"
                " แล้ว dock แล้ว seed-variance".format(craf_name, vegfr2_name))
        sources = [NoiseSource(
            name="docking_seed",
            label="ความสุ่มของ docking",
            sigma_craf=sig_c, sigma_vegfr2=sig_v,
            evidence="seed_variance.json — mean_sd ของ 5 seed")]

        # --- แหล่ง 2: การเลือกโครงสร้างโปรตีน ---
        alt = None
        for name in config.get("receptors", {}):
            if name != vegfr2_name and name.startswith("vegfr2"):
                alt = name
                break
        if alt is None:
            raise SetupError(
                "มีโครงสร้าง VEGFR2 เพียงอันเดียวใน config "
                "ประมาณความไม่แน่นอนจากการเลือกโครงสร้างไม่ได้")
        alt_all = load_affinities(db, alt)
        r_shared, sd_obs, n_shared = structure_shared_variance(
            {v["inchikey"]: v["affinity"] for v in vegfr2_all.values()},
            {v["inchikey"]: v["affinity"] for v in alt_all.values()})
        sigma_struct = noise_from_reliability(sd_obs, max(r_shared, 1e-6))
        sources.append(NoiseSource(
            name="receptor_conformation",
            label="การเลือกโครงสร้างโปรตีน",
            sigma_craf=sigma_struct, sigma_vegfr2=sigma_struct,
            evidence="{} เทียบ {} — r = {:.3f} จาก {} โมเลกุล"
                     .format(vegfr2_name, alt, r_shared, n_shared)))

        # --- แหล่ง 3: surrogate (รายงานแยก ไม่อยู่ในงบ) ---
        rmse = read_surrogate_rmse(args.ml_benchmark)
        if rmse is not None:
            sources.append(NoiseSource(
                name="surrogate",
                label="โมเดลทำนายคะแนน (ไม่อยู่ในงบ)",
                sigma_craf=rmse, sigma_vegfr2=rmse,
                evidence="ml_benchmark.json — RMSE ที่ดีที่สุด "
                         "(มีผลต่อการเลือกตัวมา dock ไม่ใช่คะแนนที่จัดอันดับ)",
                in_budget=False))

        budget = build_budget(scores, sources, iv.value, (iv.lo, iv.hi),
                              assay_sigma, args.rounds, seed)

        # ตัวกวน "ขนาดโมเลกุล" — ต้องมี SMILES จึงนับอะตอมหนักได้
        try:
            from rdkit import Chem
        except ImportError:
            Chem = None
            print("ข้าม: ไม่มี rdkit จึงวิเคราะห์ตัวกวนขนาดโมเลกุลไม่ได้",
                  file=sys.stderr)
        if Chem is not None:
            heavy, keep = [], []
            for i, r in enumerate(use):
                mol = Chem.MolFromSmiles(r.get("smiles") or "")
                if mol is None:
                    continue
                heavy.append(float(mol.GetNumHeavyAtoms()))
                keep.append(i)
            if len(keep) >= 10:
                from .evaluate import spearman as _sp
                pc = [float(use[i]["percentile_craf"]) for i in keep]
                pv = [float(use[i]["percentile_vegfr2"]) for i in keep]
                budget.confounder = analyse_size_confounder(
                    pc, pv,
                    [float(use[i]["pIC50_craf"]) for i in keep],
                    [float(use[i]["pIC50_vegfr2"]) for i in keep],
                    heavy, int(acfg["bootstrap_rounds"]), seed)
                budget.heavy_atom_rho_craf = _sp(list(zip(heavy, pc)))
                budget.heavy_atom_rho_vegfr2 = _sp(list(zip(heavy, pv)))
            else:
                print("ข้าม: อ่าน SMILES ได้เพียง {} ตัว "
                      "วิเคราะห์ตัวกวนไม่ได้".format(len(keep)),
                      file=sys.stderr)

        # เพดานของข้อมูลสาธารณะ — ค่าตั้งต้นคือสองเป้าหมายที่ใช้จัดอันดับ
        ic50_paths = args.ic50 or [
            "data/processed/chembl/RAF1_ic50.csv",
            "data/processed/chembl/KDR_ic50.csv",
        ]
        try:
            budget.n_public_ceiling, budget.n_public_per_target = \
                public_data_ceiling(ic50_paths)
        except SetupError as exc:
            print("ข้าม: นับเพดานข้อมูลสาธารณะไม่ได้ — {}".format(exc),
                  file=sys.stderr)
    except SetupError as exc:
        print("ยังทำขั้นตอนนี้ไม่ได้: {}".format(exc), file=sys.stderr)
        return 1
    finally:
        db.close()

    budget.notes = [
        "σ(pIC50) = {:.2f} มาจากวรรณกรรม (Kalliokoski et al. 2013, "
        "PLoS ONE 8(4):e61007) ไม่ได้วัดจากชุดข้อมูลนี้ เพราะสารเกือบทุกตัว"
        "มีการวัดครั้งเดียว".format(budget.assay_sigma),
        "ความไม่แน่นอนจากการเลือกโครงสร้างประมาณจาก VEGFR2 สองโครงสร้าง "
        "แล้วใช้ค่าเดียวกันกับ C-RAF ด้วย เพราะ C-RAF เป็นโมเดล homology "
        "ที่มีโครงสร้างเดียว จึงเป็นการประมาณแบบอนุรักษ์นิยม",
        "สองโครงสร้าง VEGFR2 มี SD ไม่เท่ากัน จึงไม่ใช่การวัดซ้ำแบบขนาน"
        "เต็มรูป ค่า r ที่ใช้เป็นสัดส่วนความแปรปรวนร่วม ซึ่งเป็นขอบเขตบน"
        "ของความสามารถทำซ้ำ",
        "การแก้การกด (disattenuation) สมมติว่า noise เป็นแบบบวกและไม่สัมพันธ์"
        "กับค่าจริง ถ้า noise ของ docking เอนเอียงตามขนาดโมเลกุล "
        "ข้อสมมตินี้จะไม่จริง และ ρ_จริง จะถูกประเมินสูงเกินไป",
        "ผลการทดสอบสมมติฐาน 3.1 ยังเป็น ρ = {:+.3f} [{:+.3f}, {:+.3f}] "
        "ไม่มีนัยสำคัญ ตามเดิม งบประมาณนี้อธิบายว่าทำไม ไม่ได้เปลี่ยนผล"
        .format(budget.rho_observed, budget.rho_observed_lo,
                budget.rho_observed_hi),
    ]

    print(format_budget(budget))
    out = write_budget(budget, args.out)
    print()
    print("เขียนผลแล้ว -> {}".format(out))
    return 0


if __name__ == "__main__":                                 # pragma: no cover
    sys.exit(main())
