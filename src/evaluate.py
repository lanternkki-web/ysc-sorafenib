# -*- coding: utf-8 -*-
"""
evaluate.py — ตอนที่ 10: ตัดสินด้วยเกณฑ์ที่ไม่ได้นิยามโดยวิธีใดวิธีหนึ่ง

ปัญหาที่ไฟล์นี้แก้
---------------------------------------------------------------------------
ตอนที่ 9 บอกได้แค่ว่าแต่ละวิธีหยิบอะไรมา แต่บอกไม่ได้ว่าใครดีกว่า
เพราะเกณฑ์ "ผ่านเกณฑ์เทียบซอราเฟนิบ" ถูกนิยามโดยวิธีของเราเอง
วิธีของเราจึงได้ 100% ทุกครั้งโดยอัตโนมัติ ไม่ว่าจะดีจริงหรือไม่

ไฟล์นี้ใช้เกณฑ์ที่มาจากข้างนอกทั้งหมด:

  1. **ฤทธิ์ IC50 ที่วัดจริงในห้องปฏิบัติการ** (ชุด validation 48 สาร)
     ไม่มีวิธีไหนได้เปรียบ เพราะไม่มีใครรู้ค่านี้ตอนจัดอันดับ

  2. **ความสม่ำเสมอเมื่อเปลี่ยนโครงสร้างโปรตีน** (CRR)
     วิธีที่ดีต้องให้อันดับใกล้เคียงเดิมเมื่อเปลี่ยนโครงสร้าง
     ถ้าอันดับพลิกไปหมด แปลว่าอันดับนั้นสะท้อนรายละเอียดของไฟล์ PDB
     มากกว่าสะท้อนคุณสมบัติของโมเลกุล

สี่ตัวเลขที่รายงาน
---------------------------------------------------------------------------
  Spearman RSPI vs ΔpIC50  สมมติฐาน 3.1 — คะแนนที่คำนวณได้ สัมพันธ์กับ
                           ความเลือกจำเพาะที่วัดจริงหรือไม่
  Recall@K                 แต่ละวิธีหยิบสารที่ "เลือกจำเพาะจริง" ได้กี่ตัว
  CRR                      อันดับเปลี่ยนไปแค่ไหนเมื่อเปลี่ยนโครงสร้าง
  Borda count              รวมอันดับจากหลายเกณฑ์เป็นคำตัดสินเดียว

🔴 ทุกตัวเลขต้องมาพร้อมช่วงความเชื่อมั่น
---------------------------------------------------------------------------
ชุด validation มีแค่ 48 สาร ค่า Spearman จากกลุ่มขนาดนี้แกว่งมาก
การรายงานแต่ค่า rho เดี่ยว ๆ จะทำให้เข้าใจผิดว่าแม่นกว่าความเป็นจริง
จึงใช้ bootstrap 1,000 รอบหาช่วงความเชื่อมั่น 95% ทุกค่า

ใช้งาน
---------------------------------------------------------------------------
    python -m src.cli evaluate
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from .errors import SetupError

DEFAULT_VALIDATION = "data/processed/validation_set.csv"
DEFAULT_BASELINES = "data/processed/baselines.json"


@dataclass
class Interval:
    """ค่าที่วัดได้ พร้อมช่วงความเชื่อมั่นจาก bootstrap"""
    value: float
    lo: float
    hi: float
    n: int

    def text(self, fmt: str = "{:+.3f}") -> str:
        return "{} [{}, {}]".format(
            fmt.format(self.value), fmt.format(self.lo), fmt.format(self.hi))

    @property
    def excludes_zero(self) -> bool:
        """ช่วงไม่คร่อมศูนย์ = มีหลักฐานว่าไม่ใช่ความบังเอิญ"""
        return (self.lo > 0.0) or (self.hi < 0.0)


@dataclass
class EvaluationReport:
    n_validation: int = 0
    n_strict: int = 0
    spearman_rspi: Interval | None = None
    #: ผลรอง (post-hoc) — สูตรหลักที่ใช้เรียงอันดับตั้งแต่ ธ.ค. 2569
    spearman_rspi_pw: Interval | None = None
    spearman_craf_only: Interval | None = None
    recall: dict[str, dict[int, Interval]] = field(default_factory=dict)
    #: CRR ตัวหลัก = ดัชนี Kuncheva (2007) ซึ่งหักค่าบังเอิญออกแล้ว
    crr: dict[str, Interval] = field(default_factory=dict)
    #: สัดส่วนซ้ำดิบ |A ∩ B| / K ตามสูตรที่ลงทะเบียนไว้ — รายงานคู่กันเสมอ
    crr_raw: dict[str, Interval] = field(default_factory=dict)
    #: Rank-Biased Overlap (Webber, Moffat & Zobel 2010) — เห็น "ตำแหน่ง" ด้วย
    crr_rbo: dict[str, Interval] = field(default_factory=dict)
    #: ค่าที่คาดว่าจะซ้ำกันเองโดยบังเอิญ = K/N ใช้อ่าน crr_raw ให้ถูก
    crr_chance: dict[str, float] = field(default_factory=dict)
    borda: list[tuple[str, int]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


# ===========================================================================
# bootstrap
# ===========================================================================

def bootstrap_ci(
    items: Sequence[Any],
    statistic: Callable[[Sequence[Any]], float],
    rounds: int,
    seed: int,
    alpha: float = 0.05,
) -> Interval:
    """
    ช่วงความเชื่อมั่นแบบ percentile bootstrap

    สุ่มเลือกข้อมูลคืนที่ (with replacement) ให้ได้กลุ่มขนาดเท่าเดิม
    คำนวณค่าสถิติใหม่ทุกรอบ แล้วตัดหัวตัดท้ายที่ควอนไทล์ 2.5 และ 97.5

    🔴 ต้องสุ่ม "ทั้งแถว" ไม่ใช่สุ่มแต่ละคอลัมน์แยกกัน
    ถ้าสุ่มแยก ความสัมพันธ์ระหว่างสองคอลัมน์จะถูกทำลาย แล้วช่วงที่ได้
    จะกว้างเกินจริงมาก (กลายเป็นการทดสอบสมมติฐานว่าง ไม่ใช่ช่วงของค่าจริง)
    """
    base = statistic(items)
    if len(items) < 3 or rounds <= 0:
        return Interval(base, float("nan"), float("nan"), len(items))

    rng = random.Random(seed)
    n = len(items)
    draws: list[float] = []
    for _ in range(rounds):
        sample = [items[rng.randrange(n)] for _ in range(n)]
        try:
            value = statistic(sample)
        except (ValueError, ZeroDivisionError):
            continue
        if value == value:                 # ตัด nan ออก
            draws.append(value)

    if not draws:
        return Interval(base, float("nan"), float("nan"), n)
    draws.sort()
    lo = draws[int(alpha / 2 * len(draws))]
    hi = draws[min(len(draws) - 1, int((1 - alpha / 2) * len(draws)))]
    return Interval(base, lo, hi, n)


def spearman(pairs: Sequence[tuple[float, float]]) -> float:
    """สหสัมพันธ์อันดับของ Spearman — รับเป็นคู่เพื่อให้ bootstrap สุ่มทั้งแถวได้"""
    from scipy.stats import spearmanr

    if len(pairs) < 3:
        return float("nan")
    xs = [p[0] for p in pairs]
    ys = [p[1] for p in pairs]
    rho = spearmanr(xs, ys).statistic
    return float(rho)


# ===========================================================================
# Recall@K
# ===========================================================================

def recall_at_k(
    ranked_ids: Sequence[Any], true_ids: Sequence[Any], k: int
) -> float:
    """
    สัดส่วนของ "สารที่ดีจริง" ที่วิธีนี้หยิบติดมาใน K อันดับแรก

    หารด้วยจำนวนสารที่ดีจริงทั้งหมด ไม่ใช่หารด้วย K
    เพราะถ้าหารด้วย K วิธีที่เลือกน้อยจะได้เปรียบโดยอัตโนมัติ

    🔴 นับสารที่ไม่ซ้ำกัน ไม่ใช่นับแถว
    ------------------------------------------------------------------
    เคสจริง 2 ธ.ค. 2569: ช่วงความเชื่อมั่นของ Recall@10 ขึ้นเป็น [12%, 120%]

    bootstrap สุ่มแบบคืนที่ แถวเดียวกันจึงโผล่ซ้ำได้ในกลุ่มที่สุ่มมา
    ตัวหารถูกยุบตัวซ้ำด้วย set() แต่ตัวเศษนับทีละแถว สารตัวเดียวที่โผล่
    สามครั้งจึงถูกนับเป็นสามตัว แล้วหารด้วยจำนวนที่น้อยกว่า ผลเลยเกิน 100%

    ค่าที่เกิน 100% เป็นไปไม่ได้ในนิยามของ recall ถ้าปล่อยไว้ ช่วงความเชื่อมั่น
    ในเล่มจะมีตัวเลขที่กรรมการเห็นปุ๊บก็รู้ทันทีว่าคำนวณผิด
    """
    truth = set(true_ids)
    if not truth:
        return float("nan")
    hit = len(set(ranked_ids[:k]) & truth)
    return hit / len(truth)


def true_selective(
    rows: Sequence[Mapping[str, Any]], n_true: int
) -> list[Any]:
    """
    "สารที่เลือกจำเพาะจริง" = n_true ตัวแรกเมื่อเรียงตาม ΔpIC50 ที่วัดจริง

    ใช้ค่าที่วัดจากห้องปฏิบัติการเท่านั้น ไม่แตะคะแนน docking เลย
    จึงเป็นเกณฑ์ที่ไม่มีวิธีไหนได้เปรียบ
    """
    order = sorted(rows, key=lambda r: (-float(r["delta_pIC50"]),
                                        str(r["inchikey"])))
    return [r["inchikey"] for r in order[:n_true]]


# ===========================================================================
# CRR — ความสม่ำเสมอของอันดับข้ามชุดโครงสร้าง
# ===========================================================================

def kuncheva_index(overlap: float, k: int, n: int) -> float:
    """
    ดัชนีความคงเส้นคงวาของสองชุด K อันดับแรก พร้อมการหักค่าบังเอิญ

        I = (r·n − K²) / (K·(n − K))        เมื่อ r = |A ∩ B|

    อ้างอิง: Kuncheva, L.I. (2007) "A stability index for feature selection"
    IASTED International Conference on Artificial Intelligence and Applications

    🔴 ทำไมต้องหักค่าบังเอิญ
    ------------------------------------------------------------------
    สูตรเดิมของโครงงานคือ |A ∩ B| / K เฉย ๆ ซึ่งไม่หักส่วนที่สองชุด
    บังเอิญซ้ำกันเองออก สองชุดที่สุ่มล้วน ๆ จึงได้คะแนนบวกเสมอ
    แล้วดูเหมือนมีความคงเส้นคงวาทั้งที่ไม่มีเลย

    ยิ่งกลุ่มเล็กยิ่งหลอก ตัวเลขจริงจากโครงงานนี้
        เลือก 50 จากคลังทั้งหมด 3,323 ตัว   ค่าบังเอิญ  1.5% ของ K
        เลือก 50 จากตัวที่ผ่านเงื่อนไข 177  ค่าบังเอิญ 28.2% ของ K
    วิธีที่ซ้ำกัน 20% ในกลุ่มหลังจึงแย่กว่าการสุ่ม ไม่ใช่ดีกว่า

    ค่าที่ได้
        +1   สองชุดเหมือนกันทุกตัว
         0   เท่ากับที่คาดว่าจะเกิดขึ้นเองโดยบังเอิญ
        ติดลบ  ซ้ำกันน้อยกว่าการสุ่ม
    """
    k = int(k)
    n = int(n)
    if k <= 0:
        raise SetupError("K ต้องมากกว่า 0")
    if n <= k:
        raise SetupError(
            "ดัชนีนี้ใช้ไม่ได้เมื่อ K ({}) ไม่น้อยกว่าขนาดกลุ่ม ({})\n"
            "  ถ้าเลือกทั้งกลุ่ม สองชุดจะเหมือนกันเสมอ ค่าที่ได้จึงไม่มีความหมาย\n"
            "  ลด K ลง หรือรายงานว่าวัดความคงเส้นคงวาที่ K นี้ไม่ได้"
            .format(k, n))
    if overlap > k or overlap < 0:
        raise SetupError(
            "จำนวนที่ซ้ำกัน ({}) ต้องอยู่ระหว่าง 0 ถึง K ({})".format(overlap, k))
    return (float(overlap) * n - k * k) / (k * (n - k))


def chance_overlap(k: int, n: int) -> float:
    """สัดส่วนของ K ที่คาดว่าสองชุดจะบังเอิญซ้ำกันเอง = K/n"""
    if n <= 0:
        raise SetupError("ขนาดกลุ่มต้องมากกว่า 0")
    return float(k) / float(n)


def rank_biased_overlap(
    rank_a: Sequence[Any], rank_b: Sequence[Any], p: float = 0.9
) -> float:
    """
    Rank-Biased Overlap (Webber, Moffat & Zobel 2010) — ความเหมือนของสองอันดับ
    ที่ "เห็นตำแหน่ง" ไม่ใช่แค่เห็นว่าซ้ำกันเป็นเซตหรือไม่

        RBO_ext = (X_k / k)·p^k + ((1−p)/p)·Σ_{d=1}^{k} (X_d / d)·p^d
        เมื่อ X_d = |A[:d] ∩ B[:d]| คือจำนวนที่ซ้ำกันเมื่อดูลึก d อันดับแรก

    p คือน้ำหนักของความลึก ยิ่งใกล้ 1 ยิ่งให้ความสำคัญกับอันดับท้าย ๆ ด้วย
    ที่ p = 0.9 อันดับ 10 แรกมีน้ำหนักรวมราว 86%

    🔴 ทำไมต้องเพิ่ม ทั้งที่มี Kuncheva แล้ว
    ------------------------------------------------------------------
    CRR และ Kuncheva วัดจาก "เซต" ของ K อันดับแรก สองรายชื่อที่มีสมาชิก
    ชุดเดียวกันเป๊ะแต่สลับตำแหน่งกันหมด จะได้ CRR และ Kuncheva เท่ากับ
    รายชื่อที่เหมือนกันทุกตำแหน่ง ทั้งที่อันดับจริงคนละเรื่อง RBO เห็นข้อนี้
    """
    if not 0.0 < p < 1.0:
        raise SetupError("p ต้องอยู่ระหว่าง 0 ถึง 1 (ไม่รวมปลาย)")
    a = list(rank_a)
    b = list(rank_b)
    k = min(len(a), len(b))
    if k == 0:
        return float("nan")

    seen_a: set[Any] = set()
    seen_b: set[Any] = set()
    overlap = 0                      # X_d สะสม
    weighted = 0.0                   # Σ (X_d / d)·p^d
    pw = 1.0                         # p^d ระหว่างวน (เริ่มที่ p^0 แล้วคูณก่อนใช้)
    for d in range(1, k + 1):
        pw *= p                      # ตอนนี้ pw = p^d
        x, y = a[d - 1], b[d - 1]
        # ปรับจำนวนที่ซ้ำกันเมื่อลึกขึ้นหนึ่งอันดับ
        if x == y:
            overlap += 1
        else:
            if x in seen_b:
                overlap += 1
            if y in seen_a:
                overlap += 1
        seen_a.add(x)
        seen_b.add(y)
        weighted += (overlap / d) * pw
    agreement_k = overlap / k        # X_k / k
    return agreement_k * (p ** k) + ((1.0 - p) / p) * weighted


def consistent_ranking_rate(
    rank_a: Mapping[Any, int], rank_b: Mapping[Any, int], k: int
) -> float:
    """
    สัดส่วนของ K อันดับแรกในชุด A ที่ยังอยู่ใน K อันดับแรกของชุด B

    ตอบคำถามตรง ๆ ว่า "ถ้าเปลี่ยนโครงสร้างโปรตีน รายชื่อที่เราจะเอาไป
    ทดลองจริงยังเหมือนเดิมแค่ไหน" ซึ่งเป็นคำถามเชิงปฏิบัติ
    ไม่ใช่แค่สหสัมพันธ์ของอันดับทั้งหมดที่ถูกครอบงำด้วยอันดับท้าย ๆ
    """
    if not rank_a or not rank_b:
        return float("nan")
    top_a = {m for m, r in rank_a.items() if r <= k}
    top_b = {m for m, r in rank_b.items() if r <= k}
    if not top_a:
        return float("nan")
    return len(top_a & top_b) / len(top_a)


# ===========================================================================
# Borda count
# ===========================================================================

def borda_count(
    rankings: Mapping[str, Sequence[str]]
) -> list[tuple[str, int]]:
    """
    รวมอันดับจากหลายเกณฑ์เป็นคำตัดสินเดียว

    แต่ละเกณฑ์ให้คะแนนตามอันดับ (อันดับ 1 ได้คะแนนสูงสุด) แล้วบวกกัน
    ใช้เมื่อเกณฑ์ต่าง ๆ ให้คำตอบไม่ตรงกัน ซึ่งเกิดขึ้นเป็นปกติ

    วิธีที่ไม่ปรากฏในเกณฑ์ใดเกณฑ์หนึ่งจะได้ 0 คะแนนจากเกณฑ์นั้น
    ไม่ใช่ถูกตัดออกทั้งหมด เพราะบางเกณฑ์ใช้กับบางวิธีไม่ได้
    """
    everyone = sorted({m for order in rankings.values() for m in order})
    score = {m: 0 for m in everyone}
    for order in rankings.values():
        n = len(order)
        for place, method in enumerate(order):
            score[method] += n - place
    return sorted(score.items(), key=lambda kv: (-kv[1], kv[0]))


# ===========================================================================
# การอ่านข้อมูล
# ===========================================================================

def read_validation_csv(path: str | Path) -> list[dict[str, Any]]:
    """อ่านชุดตรวจสมมติฐานที่ validation-set สร้างไว้"""
    p = Path(path)
    if not p.exists():
        raise SetupError(
            "ไม่พบไฟล์ {}\n"
            "  สร้างก่อนด้วย: python -m src.cli validation-set".format(p))
    with open(p, newline="", encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise SetupError("ไฟล์ {} ว่าง".format(p))

    out = []
    for r in rows:
        try:
            out.append({
                "inchikey": r["inchikey"],
                "ligand_id": r.get("ligand_id", ""),
                "molecule_chembl_id": r.get("molecule_chembl_id", ""),
                "pIC50_craf": float(r["pIC50_craf"]),
                "pIC50_vegfr2": float(r["pIC50_vegfr2"]),
                "delta_pIC50": float(r["delta_pIC50"]),
                "strict": str(r.get("strict", "")).strip().lower()
                          in ("true", "1"),
            })
        except (KeyError, TypeError, ValueError):
            continue
    return out


def load_scored_validation(
    db, config: Mapping[str, Any], rows: Sequence[Mapping[str, Any]],
    craf_receptor: str, vegfr2_receptor: str,
) -> list[dict[str, Any]]:
    """
    จับคู่สารชุดตรวจสมมติฐานกับคะแนน docking และแปลงเป็นเปอร์เซ็นไทล์

    🔴 ใช้สเกลเปอร์เซ็นไทล์ชุดเดียวกับที่ใช้จัดอันดับอนุพันธ์
    ถ้าสร้างสเกลใหม่จากสารชุดนี้เอง ค่าที่ได้จะไม่ใช่สเกลเดียวกับตอนที่ 8
    แล้วการสรุปว่า "RSPI ทำนายฤทธิ์จริงได้" จะไม่ครอบคลุมถึงอนุพันธ์
    """
    from .rank import rspi, rspi_potency_weighted, to_percentiles
    from .rank_results import load_affinities

    # 🔴 seed เดียวกับขั้นจัดอันดับ ไม่งั้นสเกลเปอร์เซ็นไทล์ของสองขั้นไม่ตรงกัน
    dock_seed = (config.get("docking") or {}).get("seed")
    craf = load_affinities(db, craf_receptor, dock_seed)
    vegfr2 = load_affinities(db, vegfr2_receptor, dock_seed)

    ref_craf = [v["affinity"] for v in craf.values()
                if v["source"] == "reference"]
    ref_vegfr2 = [v["affinity"] for v in vegfr2.values()
                  if v["source"] == "reference"]
    if not ref_craf or not ref_vegfr2:
        raise SetupError(
            "ยังไม่มีคะแนนของสารอ้างอิง จึงแปลงเป็นเปอร์เซ็นไทล์ไม่ได้")

    by_key_craf = {v["inchikey"]: v["affinity"] for v in craf.values()}
    by_key_vegfr2 = {v["inchikey"]: v["affinity"] for v in vegfr2.values()}

    usable = [r for r in rows
              if r["inchikey"] in by_key_craf and r["inchikey"] in by_key_vegfr2]
    if not usable:
        raise SetupError(
            "สารชุดตรวจสมมติฐานยังไม่มีคะแนน docking ครบทั้งสองเป้าหมาย\n"
            "  รันก่อน: python -m src.cli validation-set แล้ว python -m src.cli dock")

    pct_craf = to_percentiles(
        [by_key_craf[r["inchikey"]] for r in usable], ref_craf)
    pct_vegfr2 = to_percentiles(
        [by_key_vegfr2[r["inchikey"]] for r in usable], ref_vegfr2)

    # smiles จำเป็นสำหรับวิธีพื้นฐาน tanimoto ซึ่งไม่ใช้คะแนน docking เลย
    # ถ้าไม่มี วิธีนั้นจะหายไปจากตารางเปรียบเทียบโดยไม่มีอะไรฟ้อง
    keys = [r["inchikey"] for r in usable]
    smiles_by_key: dict[str, str] = {}
    if keys:
        marks = ",".join("?" * len(keys))
        for row in db.conn.execute(
                "SELECT inchikey, smiles FROM structures "
                "WHERE inchikey IN ({})".format(marks), keys):
            smiles_by_key.setdefault(row["inchikey"], row["smiles"])

    out = []
    for i, r in enumerate(usable):
        out.append({
            **r,
            "smiles": smiles_by_key.get(r["inchikey"], ""),
            "affinity_craf": by_key_craf[r["inchikey"]],
            "affinity_vegfr2": by_key_vegfr2[r["inchikey"]],
            "percentile_craf": pct_craf[i],
            "percentile_vegfr2": pct_vegfr2[i],
            "rspi": rspi(pct_craf[i], pct_vegfr2[i]),
            "rspi_pw": rspi_potency_weighted(pct_craf[i], pct_vegfr2[i]),
        })
    return out


def ranking_positions(
    rows: Sequence[Mapping[str, Any]], key: str = "molecule_id"
) -> dict[Any, int]:
    """แปลงตารางที่เรียงแล้วเป็น {รหัสโมเลกุล: อันดับ} เริ่มที่ 1"""
    return {r[key]: i + 1 for i, r in enumerate(rows)}


# ===========================================================================
# การประเมินแต่ละด้าน
# ===========================================================================

def evaluate_hypothesis(
    scored: Sequence[Mapping[str, Any]], config: Mapping[str, Any],
    strict_only: bool = True,
) -> tuple[Interval, Interval, int, Interval]:
    """
    สมมติฐาน 3.1 — RSPI ต้องสัมพันธ์ทางบวกกับ ΔpIC50 ที่วัดจริง

    คืน (RSPI สูตรผลต่าง = ผลหลัก, C-RAF อย่างเดียว, n, PW-RSPI = ผลรอง)

    เทียบกับ "เปอร์เซ็นไทล์ C-RAF อย่างเดียว" ไปด้วย เพื่อตอบคำถามว่า
    การรวมสองเป้าหมายเข้าด้วยกันช่วยอะไรจริงไหม ถ้าใช้ C-RAF อย่างเดียว
    ก็ทำนายได้พอกัน แปลว่าส่วนของ VEGFR2 ไม่ได้เพิ่มข้อมูลอะไร
    """
    acfg = config["analysis"]
    rounds = int(acfg["bootstrap_rounds"])
    seed = int(acfg["random_seed"])

    use = [r for r in scored if r["strict"]] if strict_only else list(scored)
    rspi_pairs = [(r["rspi"], r["delta_pIC50"]) for r in use]
    craf_pairs = [(r["percentile_craf"], r["delta_pIC50"]) for r in use]
    # 🔴 สูตรหลักที่ใช้เรียงอันดับเปลี่ยนเป็น PW-RSPI แล้ว แต่ข้อ 3.1
    # ลงทะเบียนไว้ด้วยสูตรผลต่าง จึงยังรายงานสูตรผลต่างเป็นผลหลัก
    # และรายงาน PW-RSPI คู่กันในฐานะผลรอง (post-hoc) ห้ามสลับที่กัน
    pw_pairs = [(r.get("rspi_pw", r["rspi"]), r["delta_pIC50"]) for r in use]

    return (bootstrap_ci(rspi_pairs, spearman, rounds, seed),
            bootstrap_ci(craf_pairs, spearman, rounds, seed + 1),
            len(use),
            bootstrap_ci(pw_pairs, spearman, rounds, seed))


def _order_by_score(score):
    """แปลงฟังก์ชันให้คะแนน เป็นฟังก์ชันที่คืนลำดับของ inchikey"""
    def ranker(sample, rng):
        order = sorted(sample, key=lambda r: (-score(r), str(r["inchikey"])))
        return [r["inchikey"] for r in order]
    return ranker


def _order_pareto(sora_craf: float, sora_vegfr2: float,
                  rspi_variant_name: str | None = None):
    """
    ลำดับของวิธีเรา — ต้องเหมือนกับที่ rank_results ใช้จัดตารางอันดับ

    ตัวที่ผ่านเงื่อนไขขึ้นก่อน เรียงตามชั้น Pareto แล้ว crowding
    ตัวที่ไม่ผ่านต่อท้าย เรียงตาม RSPI พร้อมตัวตัดสินเสมอ
    """
    from .rank import rank_molecules, rspi_variant

    sort_key = rspi_variant(rspi_variant_name)[1]

    def ranker(sample, rng):
        mols = rank_molecules([float(r["percentile_craf"]) for r in sample],
                              [float(r["percentile_vegfr2"]) for r in sample],
                              sora_craf, sora_vegfr2)
        order = sorted(
            range(len(sample)),
            key=lambda i: (mols[i].front_rank == 0, mols[i].front_rank,
                           -mols[i].crowding,
                           *sort_key(mols[i].percentile_craf,
                                     mols[i].percentile_vegfr2)))
        return [str(sample[i]["inchikey"]) for i in order]
    return ranker


def _order_constraint_only(sora_craf: float, sora_vegfr2: float):
    """
    กรองด้วยเงื่อนไขอย่างเดียว แล้วสุ่มลำดับในแต่ละกลุ่ม

    🔴 ห้ามเรียงตามลำดับของวิธีเรา ไม่งั้นผลจะเท่ากันเสมอแล้วสรุปอะไรไม่ได้
    วิธีนี้มีไว้แยกผลของการกรองด้วยเงื่อนไข ออกจากผลของการจัดอันดับ Pareto
    """
    from .rank import passes_constraints

    def ranker(sample, rng):
        ok, no = [], []
        for r in sample:
            target = ok if passes_constraints(
                float(r["percentile_craf"]), float(r["percentile_vegfr2"]),
                sora_craf, sora_vegfr2) else no
            target.append(str(r["inchikey"]))
        rng.shuffle(ok)
        rng.shuffle(no)
        return ok + no
    return ranker


def _order_tanimoto(config: Mapping[str, Any]):
    """
    ความคล้ายกับซอราเฟนิบ — ไม่ใช้คะแนน docking เลย

    ใช้ add_tanimoto ตัวเดียวกับตอนที่ 9 เพื่อให้ลายนิ้วมือและรัศมี
    เป็นชุดเดียวกันทั้งโครงงาน ถ้าคำนวณเองที่นี่อีกชุด ตัวเลขสองตอน
    จะเทียบกันไม่ได้โดยไม่มีอะไรฟ้อง
    """
    from .baselines import add_tanimoto

    def ranker(sample, rng):
        rows = add_tanimoto(sample, config)
        rows.sort(key=lambda r: (-float(r["tanimoto"]), str(r["inchikey"])))
        return [str(r["inchikey"]) for r in rows]
    return ranker


def evaluate_recall(
    scored: Sequence[Mapping[str, Any]], config: Mapping[str, Any],
    strict_only: bool = True,
    sora_craf: float | None = None, sora_vegfr2: float | None = None,
) -> dict[str, dict[int, Interval]]:
    """
    Recall@K ของแต่ละวิธี บนชุดที่รู้ฤทธิ์จริง

    🔴 ทุกวิธีจัดอันดับสารชุดเดียวกัน ด้วยข้อมูลที่ได้จาก docking เท่านั้น
    แล้ววัดว่าหยิบสารที่ "เลือกจำเพาะจริง" ติดมากี่ตัว
    ไม่มีวิธีไหนเห็นค่า ΔpIC50 ตอนจัดอันดับ
    """
    from .rank import rspi_variant

    acfg = config["analysis"]
    k_values = [int(k) for k in acfg["k_values"]]
    rounds = int(acfg["bootstrap_rounds"])
    seed = int(acfg["random_seed"])
    weights = [float(w) for w in acfg["weighted_sum_weights"]]

    use = [r for r in scored if r["strict"]] if strict_only else list(scored)
    if not use:
        return {}

    # baseline "rspi_only" ใช้สูตรเดียวกับที่ config เลือกไปเรียงอันดับ
    rspi_variant_name = (acfg.get("rspi") or {}).get("variant")
    rspi_value = rspi_variant(rspi_variant_name)[0]

    rankers: dict[str, Any] = {
        "rspi_only": _order_by_score(
            lambda r: rspi_value(float(r["percentile_craf"]),
                                 float(r["percentile_vegfr2"]))),
        "craf_only": _order_by_score(lambda r: float(r["percentile_craf"])),
        "vegfr2_only": _order_by_score(
            lambda r: -float(r["percentile_vegfr2"])),
    }

    # 🔴 วิธีของเราและอีกสองวิธีพื้นฐาน ต้องอยู่ในตารางนี้ด้วย
    # ตอนที่ 9 ใช้เกณฑ์ที่วิธีเรานิยามเอง จึงตัดสินไม่ได้ ที่นี่คือที่เดียว
    # ที่ตัดสินด้วยเกณฑ์เป็นกลาง ถ้าไม่มีวิธีเราอยู่ ก็แปลว่าทั้งโครงงาน
    # ไม่เคยวัดวิธีของตัวเองด้วยเกณฑ์ที่ไม่ได้นิยามเองเลยสักครั้ง
    if sora_craf is not None and sora_vegfr2 is not None:
        rankers["pareto"] = _order_pareto(sora_craf, sora_vegfr2,
                                          rspi_variant_name)
        rankers["constraint_only"] = _order_constraint_only(
            sora_craf, sora_vegfr2)
    if any(r.get("smiles") for r in use):
        rankers["tanimoto"] = _order_tanimoto(config)

    for w in weights:
        rankers["weighted_w{:g}".format(w)] = _order_by_score(
            lambda r, w=w: w * float(r["percentile_craf"])
            + (1.0 - w) * (100.0 - float(r["percentile_vegfr2"])))

    out: dict[str, dict[int, Interval]] = {}
    for name, ranker in rankers.items():
        out[name] = {}
        for k in k_values:
            if k >= len(use):
                continue
            n_true = k

            def statistic(sample, ranker=ranker, k=k, n_true=n_true,
                          name=name):
                import random as _random
                truth = true_selective(sample, n_true)
                # 🔴 สุ่มด้วย seed ที่ผูกกับวิธีและ K เพื่อให้ผลซ้ำได้เสมอ
                rng = _random.Random("{}|{}|{}".format(name, k, seed))
                return recall_at_k(ranker(sample, rng), truth, k)

            out[name][k] = bootstrap_ci(use, statistic, rounds, seed + k)

    # สุ่ม: ค่าคาดหวังคือ K/N ใส่ไว้เป็นเส้นฐานให้เทียบ
    out["random"] = {}
    for k in k_values:
        if k >= len(use):
            continue
        expected = k / len(use)
        out["random"][k] = Interval(expected, expected, expected, len(use))
    return out


@dataclass
class CrrResult:
    """ผลความคงเส้นคงวาข้ามโครงสร้าง — สามตัววัดบนรายชื่อคู่เดียวกัน"""
    kuncheva: dict[str, Interval] = field(default_factory=dict)
    raw: dict[str, Interval] = field(default_factory=dict)
    rbo: dict[str, Interval] = field(default_factory=dict)
    chance: dict[str, float] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)


def evaluate_crr(db, config: Mapping[str, Any]) -> CrrResult:
    """
    CRR — อันดับเปลี่ยนไปแค่ไหนเมื่อเปลี่ยนโครงสร้างโปรตีน

    🔴 ตัววัดหลักคือดัชนี Kuncheva ไม่ใช่สัดส่วนซ้ำดิบ (ธ.ค. 2569)
    ------------------------------------------------------------------
    สูตรที่เขียนไว้ในข้อเสนอคือ CRR = |A ∩ B| / K ซึ่งเป็นสูตรที่ตั้งขึ้นเอง
    และ **ไม่หักส่วนที่สองรายชื่อบังเอิญซ้ำกันเอง** ออก สองชุดที่สุ่มล้วน ๆ
    จึงได้คะแนนบวกเสมอ อ่านแล้วเหมือนมีความคงเส้นคงวาทั้งที่ไม่มีเลย

    ตัววัดหลักจึงเปลี่ยนเป็นดัชนีความเสถียรของ Kuncheva ซึ่งเป็นสูตรที่
    ตีพิมพ์และอ้างอิงได้ หักค่าบังเอิญออกแล้ว (0 = เท่ากับการสุ่ม)

        Kuncheva, L.I. (2007) "A stability index for feature selection",
        Proc. IASTED Int. Conf. on Artificial Intelligence and Applications,
        Innsbruck, pp. 390–395.

    และรายงาน Rank-Biased Overlap คู่กัน เพราะทั้ง CRR และ Kuncheva วัดจาก
    "เซต" เท่านั้น สองรายชื่อที่สมาชิกชุดเดียวกันแต่สลับตำแหน่งกันหมด
    จะได้คะแนนเท่ากับรายชื่อที่เหมือนกันทุกตำแหน่ง RBO เห็นข้อนี้

        Webber, W., Moffat, A. & Zobel, J. (2010) "A similarity measure for
        indefinite rankings", ACM TOIS 28(4):20. doi:10.1145/1852102.1852106

    สัดส่วนซ้ำดิบยังคำนวณและเขียนลงไฟล์ในชื่อ crr_raw เพราะเป็นสูตรที่
    ลงทะเบียนไว้ล่วงหน้า ห้ามเปลี่ยนตัววัดแล้วรายงานเฉพาะตัวใหม่

    ทำได้เฉพาะเป้าหมายที่มีโครงสร้างสองชุดที่ใช้ dock ได้จริง
    ถ้าไม่มี คืนผลว่าง พร้อมหมายเหตุ ไม่ใช่โยน error
    เพราะส่วนอื่นของการประเมินยังทำได้ และ "ทำไม่ได้" ก็เป็นผลที่ต้องรายงาน
    """
    from .rank_results import build_ranking
    from .reference_set import receptor_not_ready

    acfg = config["analysis"]
    k_values = [int(k) for k in acfg["k_values"]]
    result = CrrResult()
    notes = result.notes
    receptors = config.get("receptors") or {}

    pairs: dict[str, dict[int, str]] = {}
    for name, rec in receptors.items():
        target = str(rec.get("target", ""))
        which = int(rec.get("set", 0))
        if receptor_not_ready(name, rec):
            continue
        pairs.setdefault(target, {})[which] = name

    for target, by_set in sorted(pairs.items()):
        if 1 not in by_set or 2 not in by_set:
            if target in ("CRAF", "VEGFR2"):
                notes.append(
                    "{}: มีโครงสร้างชุดเดียว ({}) จึงวัด CRR ไม่ได้".format(
                        target, ", ".join(sorted(by_set.values()))))
            continue

        base_rows, _ = build_ranking(db, config)
        swapped = json.loads(json.dumps(
            {k: v for k, v in config.items() if k != "receptors"}))
        swapped["receptors"] = dict(receptors)
        # 🔴 เปลี่ยนเฉพาะโครงสร้างของเป้าหมายนี้ อย่างอื่นเหมือนเดิมทุกอย่าง
        # ถ้าเปลี่ยนมากกว่าหนึ่งอย่าง จะแยกไม่ออกว่าอันดับเปลี่ยนเพราะอะไร
        swapped["receptors"][by_set[1]] = {
            **receptors[by_set[1]], "set": 99}
        swapped["receptors"][by_set[2]] = {
            **receptors[by_set[2]], "set": 1}
        try:
            alt_rows, _ = build_ranking(db, swapped)
        except SetupError as exc:
            notes.append("{}: วัด CRR ไม่ได้ — {}".format(target, exc))
            continue

        rank_a = ranking_positions(base_rows)
        rank_b = ranking_positions(alt_rows)
        # รายชื่อ K อันดับแรก "เรียงตามอันดับ" — RBO ต้องเห็นตำแหน่ง
        order_a = [r["molecule_id"] for r in base_rows]
        order_b = [r["molecule_id"] for r in alt_rows]
        n_pool = min(len(rank_a), len(rank_b))
        for k in k_values:
            key = "{}@{}".format(target, k)
            raw = consistent_ranking_rate(rank_a, rank_b, k)
            result.raw[key] = Interval(raw, raw, raw, n_pool)
            result.chance[key] = chance_overlap(k, n_pool)
            overlap = round(raw * min(k, n_pool))
            try:
                idx = kuncheva_index(overlap, min(k, n_pool), n_pool)
            except SetupError as exc:
                notes.append("{}: วัดดัชนี Kuncheva ไม่ได้ — {}".format(key, exc))
            else:
                result.kuncheva[key] = Interval(idx, idx, idx, n_pool)
            rbo = rank_biased_overlap(order_a[:k], order_b[:k])
            result.rbo[key] = Interval(rbo, rbo, rbo, n_pool)
        notes.append("{}: เทียบ {} กับ {}".format(
            target, by_set[1], by_set[2]))
    return result


def rank_methods_by(
    recall: Mapping[str, Mapping[int, Interval]], k: int
) -> list[str]:
    """เรียงวิธีจากดีไปแย่ที่ค่า K หนึ่งค่า ตัดสินเสมอด้วยชื่อวิธี"""
    have = [(name, ks[k].value) for name, ks in recall.items() if k in ks]
    have.sort(key=lambda kv: (-kv[1], kv[0]))
    return [name for name, _v in have]


# ===========================================================================
# รายงาน
# ===========================================================================

def format_report(report: EvaluationReport, config: Mapping[str, Any]) -> str:
    lines = ["=" * 74,
             "ตอนที่ 10 — ตัดสินด้วยเกณฑ์จากข้างนอก",
             "=" * 74, "",
             "  สารที่มีฤทธิ์วัดจริงและ dock ครบ      {:>6,}".format(
                 report.n_validation),
             "  ในนั้นข้อมูลไม่ขัดกันเอง (strict)     {:>6,}".format(
                 report.n_strict),
             ""]

    if report.spearman_rspi is not None:
        s = report.spearman_rspi
        lines += ["-" * 74,
                  "สมมติฐาน 3.1 — RSPI สัมพันธ์กับความเลือกจำเพาะที่วัดจริงหรือไม่",
                  "",
                  "  Spearman rho (RSPI vs ΔpIC50)      {}".format(s.text()),
                  "  n = {}".format(s.n)]
        if report.spearman_rspi_pw is not None:
            w = report.spearman_rspi_pw
            lines.append(
                "  ผลรอง: PW-RSPI (สูตรหลักที่ใช้เรียงอันดับ) {}".format(w.text()))
            lines.append(
                "         🔴 post-hoc — ข้อ 3.1 ลงทะเบียนด้วยสูตรผลต่าง")
        if report.spearman_craf_only is not None:
            c = report.spearman_craf_only
            lines.append(
                "  เทียบ: C-RAF อย่างเดียว             {}".format(c.text()))
        lines.append("")
        if s.excludes_zero and s.value > 0:
            lines.append("  ✅ ช่วงความเชื่อมั่นไม่คร่อมศูนย์และเป็นบวก")
            lines.append("     มีหลักฐานว่า RSPI สัมพันธ์กับฤทธิ์จริง")
        elif s.excludes_zero and s.value < 0:
            lines.append("  🔴 สหสัมพันธ์เป็นลบอย่างมีนัย — ทำนายกลับทิศ")
            lines.append("     ต้องรายงานตามตรงและหาสาเหตุก่อนสรุปอะไรต่อ")
        else:
            lines.append("  ⚠️  ช่วงความเชื่อมั่นคร่อมศูนย์")
            lines.append("     ยังสรุปไม่ได้ว่า RSPI ทำนายฤทธิ์จริงได้")
            lines.append("     ไม่ใช่หลักฐานว่าทำนายไม่ได้ แต่เป็นว่าข้อมูลยังไม่พอ")
        lines.append("")

    if report.recall:
        lines += ["-" * 74, "Recall@K บนชุดที่รู้ฤทธิ์จริง", ""]
        k_values = sorted({k for ks in report.recall.values() for k in ks})
        header = "  {:<26}".format("วิธี") + "".join(
            "{:>15}".format("K={}".format(k)) for k in k_values)
        lines.append(header)
        order = rank_methods_by(report.recall, k_values[0]) if k_values else []
        for name in order:
            row = "  {:<26}".format(name)
            for k in k_values:
                iv = report.recall.get(name, {}).get(k)
                row += "{:>15}".format(
                    "{:.2f}".format(iv.value) if iv else "-")
            lines.append(row)
        lines += ["",
                  "  เส้นฐาน 'random' คือค่าคาดหวังจากการสุ่ม (K/N)",
                  "  วิธีที่ไม่ชนะเส้นนี้อย่างชัดเจน ถือว่าไม่มีประโยชน์", ""]

    if report.crr or report.crr_raw:
        lines += ["-" * 74,
                  "ความคงเส้นคงวาของอันดับเมื่อเปลี่ยนโครงสร้างโปรตีน", "",
                  "  {:<16}{:>12}{:>12}{:>12}{:>12}".format(
                      "", "Kuncheva", "ซ้ำดิบ", "บังเอิญ", "RBO")]
        for key in sorted(report.crr_raw or report.crr):
            def _v(d, fmt="{:>12.3f}"):
                iv = d.get(key)
                return "-" * 12 if iv is None else fmt.format(iv.value)
            chance = report.crr_chance.get(key)
            lines.append("  {:<16}{}{}{}{}".format(
                key, _v(report.crr),
                _v(report.crr_raw, "{:>12.1%}"),
                "-" * 12 if chance is None else "{:>12.1%}".format(chance),
                _v(report.crr_rbo)))
        lines += ["",
                  "  Kuncheva = ตัววัดหลัก หักค่าบังเอิญแล้ว (0 = เท่าการสุ่ม)",
                  "  ซ้ำดิบ = |A ∩ B| / K ตามสูตรที่ลงทะเบียนไว้ ต้องอ่านเทียบ"
                  "คอลัมน์ 'บังเอิญ'",
                  "  RBO = เห็นตำแหน่งในอันดับด้วย ไม่ใช่แค่ว่าซ้ำกันเป็นเซต",
                  ""]
    for note in report.notes:
        lines.append("  หมายเหตุ: {}".format(note))
    if report.notes:
        lines.append("")

    if report.borda:
        lines += ["-" * 74, "Borda count — รวมอันดับจากทุกเกณฑ์", ""]
        for place, (name, score) in enumerate(report.borda, start=1):
            lines.append("  {:>2}. {:<26}{:>6}".format(place, name, score))
        lines.append("")

    lines.append("=" * 74)
    return "\n".join(lines)


def write_report(report: EvaluationReport, path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)

    def pack(iv: Interval | None) -> dict | None:
        return asdict(iv) if iv is not None else None

    payload = {
        "n_validation": report.n_validation,
        "n_strict": report.n_strict,
        "spearman_rspi": pack(report.spearman_rspi),
        "spearman_rspi_pw": pack(report.spearman_rspi_pw),
        "spearman_craf_only": pack(report.spearman_craf_only),
        "recall": {name: {str(k): asdict(iv) for k, iv in ks.items()}
                   for name, ks in report.recall.items()},
        "crr": {k: asdict(v) for k, v in report.crr.items()},
        "crr_raw": {k: asdict(v) for k, v in report.crr_raw.items()},
        "crr_rbo": {k: asdict(v) for k, v in report.crr_rbo.items()},
        "crr_chance": dict(report.crr_chance),
        "borda": report.borda,
        "notes": report.notes,
    }
    with open(p, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)
    return p


# ===========================================================================
# CLI
# ===========================================================================

def main(argv: Sequence[str] | None = None) -> int:
    from .db import Database, load_config
    from .rank_results import _receptor_for_target

    ap = argparse.ArgumentParser(
        prog="python -m src.cli evaluate",
        description="ตอนที่ 10 — ตัดสินด้วยเกณฑ์จากข้างนอก")
    ap.add_argument("--config", default="config/config.yaml")
    ap.add_argument("--validation", default=DEFAULT_VALIDATION)
    ap.add_argument("--out", default="data/processed/evaluation.json")
    ap.add_argument("--all-compounds", action="store_true",
                    help="ใช้สารทุกตัว ไม่เฉพาะที่ข้อมูลไม่ขัดกันเอง")
    ap.add_argument("--skip-crr", action="store_true")
    args = ap.parse_args(list(argv) if argv is not None else None)

    config = load_config(args.config)
    strict_only = not args.all_compounds

    try:
        rows = read_validation_csv(args.validation)
    except SetupError as exc:
        print("ยังทำขั้นตอนนี้ไม่ได้: {}".format(exc), file=sys.stderr)
        return 1

    db = Database(config["paths"]["database"], config=config)
    report = EvaluationReport()
    try:
        craf_name = _receptor_for_target(config, "CRAF")
        vegfr2_name = _receptor_for_target(config, "VEGFR2")
        scored = load_scored_validation(
            db, config, rows, craf_name, vegfr2_name)
        report.n_validation = len(scored)
        report.n_strict = sum(1 for r in scored if r["strict"])

        rspi_iv, craf_iv, n_used, pw_iv = evaluate_hypothesis(
            scored, config, strict_only)
        report.spearman_rspi_pw = pw_iv
        report.spearman_rspi = rspi_iv
        report.spearman_craf_only = craf_iv
        # เปอร์เซ็นไทล์ของซอราเฟนิบ จำเป็นสำหรับวิธีเราและ constraint_only
        from .rank_results import build_ranking
        _rows, rank_rep = build_ranking(db, config)
        report.recall = evaluate_recall(
            scored, config, strict_only,
            sora_craf=rank_rep.sorafenib_percentile_craf,
            sora_vegfr2=rank_rep.sorafenib_percentile_vegfr2)

        if not args.skip_crr:
            crr = evaluate_crr(db, config)
            report.crr = crr.kuncheva
            report.crr_raw = crr.raw
            report.crr_rbo = crr.rbo
            report.crr_chance = crr.chance
            report.notes = crr.notes
    except SetupError as exc:
        print("ยังทำขั้นตอนนี้ไม่ได้: {}".format(exc), file=sys.stderr)
        return 1
    finally:
        db.close()

    k_values = sorted({k for ks in report.recall.values() for k in ks})
    report.borda = borda_count({
        "recall@{}".format(k): rank_methods_by(report.recall, k)
        for k in k_values}) if k_values else []

    print(format_report(report, config))
    out = write_report(report, args.out)
    print()
    print("เขียนผลแล้ว -> {}".format(out))
    return 0


if __name__ == "__main__":                                 # pragma: no cover
    sys.exit(main())
