# -*- coding: utf-8 -*-
"""
consistency.py — สมมติฐาน 3.2: อันดับคงเส้นคงวาแค่ไหนเมื่อเปลี่ยนโครงสร้างโปรตีน

คำถามที่ไฟล์นี้ตอบ
---------------------------------------------------------------------------
ถ้าเปลี่ยนไฟล์โครงสร้างโปรตีนที่ใช้ dock รายชื่อโมเลกุลที่เราจะเอาไป
ทดลองจริงยังเหมือนเดิมแค่ไหน และวิธีของเราคงเส้นคงวากว่าวิธีพื้นฐานหรือไม่

VEGFR2 มีโครงสร้างผลึกสองตัวที่ใช้ได้
    4ASD  รูปทรง DFG-out
    3WZD  รูปทรง DFG-in
ส่วน C-RAF มีแค่ homology model ตัวเดียว จึงวัดได้เฉพาะฝั่ง VEGFR2

🔴 สามเรื่องที่ต้องรู้ก่อนอ่านตัวเลขในไฟล์นี้
---------------------------------------------------------------------------
1. ใช้ Kuncheva index ไม่ใช่สัดส่วนที่ซ้ำกันดิบ ๆ
   สูตรเดิมของโครงงานคือ |A ∩ B| / K ซึ่งไม่หักส่วนที่บังเอิญซ้ำกันออก
   เลือก 50 จาก 177 ตัว บังเอิญซ้ำกันเองได้ถึง 28% อยู่แล้ว
   อ้างอิง Kuncheva (2007) A stability index for feature selection

2. ตัววัดนี้ให้รางวัลวิธีที่ "ไม่สนใจข้อมูล"
   tanimoto ดูแค่ความคล้ายกับซอราเฟนิบ craf_only ดูแค่ C-RAF
   ทั้งคู่ไม่ได้ใช้ VEGFR2 เลย อันดับจึงไม่ขยับและได้คะแนนเต็มอัตโนมัติ
   ไม่ใช่เพราะเสถียร แต่เพราะหูหนวกต่อสิ่งที่เราเปลี่ยน
   รายงานจึงทำเครื่องหมายวิธีพวกนี้ไว้เสมอ และห้ามอ่านคะแนนเต็มเป็นชัยชนะ

3. ต้องอ่านคู่กับ Recall@K เสมอ
   วิธีที่คงเส้นคงวาแต่เลือกของไม่ดี ไม่มีประโยชน์
   ความคงเส้นคงวาเป็นเงื่อนไขจำเป็น ไม่ใช่เงื่อนไขเพียงพอ

ใช้งาน
---------------------------------------------------------------------------
    python -m src.cli consistency
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .errors import SetupError

#: ทุกวิธีที่นำมาเทียบ — วิธีเราหนึ่ง บวกวิธีพื้นฐานห้าวิธีตามข้อเสนอ 6.3 ข้อ 7
METHODS = ("pareto", "random", "tanimoto", "craf_only", "rspi_only",
           "constraint_only")

OUR_METHOD = "pareto"

#: วิธีที่ไม่ได้ใช้คะแนน VEGFR2 เลย จึงได้คะแนนเต็มโดยอัตโนมัติ
#: เก็บไว้เป็นค่าคงที่เพื่อให้รายงานทำเครื่องหมายได้ และเทสต์ตรึงไว้ได้
STRUCTURE_BLIND = frozenset({"tanimoto", "craf_only"})

#: ขอบของช่วงที่ใกล้ศูนย์กว่านี้ ถือว่าคำตัดสินไม่เสถียร
EDGE_TOLERANCE = 0.005

METHOD_LABELS = {
    "pareto": "Pareto front + crowding (วิธีของเรา)",
    "random": "สุ่ม",
    "tanimoto": "ความคล้ายซอราเฟนิบ",
    "craf_only": "เปอร์เซ็นไทล์ C-RAF อย่างเดียว",
    "rspi_only": "RSPI อย่างเดียว",
    "constraint_only": "กรองเงื่อนไขอย่างเดียว แล้วสุ่ม",
}


# ===========================================================================
# ข้อมูลที่ใช้
# ===========================================================================

@dataclass
class Pool:
    """
    ผู้สมัครทั้งหมดพร้อมคะแนนจากโครงสร้างทั้งสองชุด

    เปอร์เซ็นไทล์คิดจากชุดสารอ้างอิง ไม่ใช่จากคลังเอง การสุ่มกลุ่มย่อย
    ตอน bootstrap จึงไม่ทำให้เปอร์เซ็นไทล์เปลี่ยน ซึ่งถูกต้องแล้ว
    เพราะสิ่งที่เราอยากรู้คือความผันผวนจากองค์ประกอบของคลัง
    ไม่ใช่ความผันผวนของสเกลที่ใช้วัด
    """
    ids: np.ndarray
    craf: np.ndarray
    vegfr2_a: np.ndarray
    vegfr2_b: np.ndarray
    tanimoto: np.ndarray
    sora_craf: float
    sora_vegfr2: float

    def __len__(self) -> int:
        return int(len(self.ids))

    def passes(self, vegfr2: np.ndarray) -> np.ndarray:
        """เงื่อนไขเทียบซอราเฟนิบ ตามข้อเสนอ: C-RAF ไม่แย่ลง และ VEGFR2 ลดลงจริง"""
        return (self.craf >= self.sora_craf) & (vegfr2 < self.sora_vegfr2)

    def subset(self, idx: np.ndarray) -> "Pool":
        return Pool(ids=self.ids[idx], craf=self.craf[idx],
                    vegfr2_a=self.vegfr2_a[idx], vegfr2_b=self.vegfr2_b[idx],
                    tanimoto=self.tanimoto[idx],
                    sora_craf=self.sora_craf, sora_vegfr2=self.sora_vegfr2)


# ===========================================================================
# การเลือก K ตัวแรกของแต่ละวิธี
# ===========================================================================

def _top_indices(score: np.ndarray, k: int) -> list[int]:
    """ดัชนีของ k ค่าที่สูงที่สุด ตัดสินเสมอด้วยดัชนี เพื่อให้ผลซ้ำได้เสมอ"""
    order = np.lexsort((np.arange(len(score)), -score))
    return [int(i) for i in order[:k]]


def select_indices(method: str, pool: Pool, vegfr2: np.ndarray, k: int,
                   rng: np.random.Generator,
                   rspi_variant_name: str | None = None) -> list[int]:
    """
    เลือก K ตัวแรกด้วยวิธีที่ระบุ คืนดัชนีภายใน pool

    🔴 ทุกวิธีต้องผ่านฟังก์ชันนี้ ทั้งตอนคิดค่าจริงและตอน bootstrap
    ถ้าสองที่นั้นเลือกคนละแบบ ช่วงความเชื่อมั่นจะไม่ได้อธิบายค่าที่รายงาน
    """
    from .rank import rank_molecules, rspi_variant, select_top_k

    n = len(pool)
    if method not in METHODS:
        raise SetupError("ไม่รู้จักวิธี {!r} — ที่มี: {}"
                         .format(method, ", ".join(METHODS)))
    if k <= 0:
        raise SetupError("K ต้องมากกว่า 0")

    if method == "random":
        return [int(i) for i in rng.choice(n, size=min(k, n), replace=False)]

    if method == "tanimoto":
        return _top_indices(pool.tanimoto, k)

    if method == "craf_only":
        return _top_indices(pool.craf, k)

    if method == "rspi_only":
        # 🔴 คีย์สองชั้น (ค่าดัชนี, ตัวตัดสินเสมอ) เรียงจากน้อยไปมาก = ดีที่สุดก่อน
        # ชั้นสุดท้ายเป็นดัชนีในกลุ่ม เพื่อให้ผลซ้ำได้เสมอเหมือน _top_indices
        sort_key = rspi_variant(rspi_variant_name)[1]
        order = sorted(range(len(pool.craf)),
                       key=lambda i: (*sort_key(pool.craf[i], vegfr2[i]), i))
        return [int(i) for i in order[:k]]

    if method == "constraint_only":
        ok = np.flatnonzero(pool.passes(vegfr2))
        if ok.size == 0:
            return []
        take = min(k, int(ok.size))
        return [int(ok[i]) for i in rng.choice(ok.size, size=take, replace=False)]

    # วิธีของเรา: Pareto front แล้ว crowding ภายในชั้นเดียวกัน
    molecules = rank_molecules(list(pool.craf), list(vegfr2),
                               pool.sora_craf, pool.sora_vegfr2)
    return [int(i) for i in select_top_k(molecules, k, rspi_variant_name)]


# ===========================================================================
# ตารางผลหลัก
# ===========================================================================

@dataclass
class MethodConsistency:
    method: str
    k: int
    overlap: int
    raw_rate: float
    index: float
    rbo: float
    structure_blind: bool
    n_selected_a: int
    n_selected_b: int


def _index_for(pool: Pool, method: str, k: int, seed: int,
               rspi_variant_name: str | None = None
               ) -> tuple[float, float, int, int, int]:
    """คืน (Kuncheva, RBO, จำนวนที่ซ้ำ, จำนวนที่เลือกได้ชุด A, ชุด B)"""
    from .evaluate import kuncheva_index, rank_biased_overlap

    # เก็บเป็นลิสต์เรียงอันดับ ไม่ใช่เซต เพราะ RBO ต้องเห็นตำแหน่ง
    list_a = select_indices(method, pool, pool.vegfr2_a, k,
                            np.random.default_rng(seed), rspi_variant_name)
    # 🔴 คนละ seed สำหรับชุด B ของวิธีที่มีการสุ่ม
    # ถ้าใช้ seed เดียวกัน random จะหยิบชุดเดิมเป๊ะแล้วได้คะแนนเต็ม
    # ทั้งที่ความเหมือนนั้นมาจากตัวเลขสุ่มชุดเดียวกัน ไม่ใช่จากโครงสร้างโปรตีน
    list_b = select_indices(method, pool, pool.vegfr2_b, k,
                            np.random.default_rng(seed + 10_000),
                            rspi_variant_name)
    a, b = set(list_a), set(list_b)
    if not a or not b:
        return float("nan"), float("nan"), 0, len(a), len(b)
    eff_k = min(len(a), len(b))
    overlap = len(a & b)
    return (kuncheva_index(overlap, eff_k, len(pool)),
            rank_biased_overlap(list_a, list_b),
            overlap, len(a), len(b))


def consistency_table(pool: Pool, k_values: Sequence[int],
                      seed: int = 42,
                      rspi_variant_name: str | None = None
                      ) -> list[MethodConsistency]:
    """ความคงเส้นคงวาของทุกวิธีที่ทุกค่า K บนกลุ่มเดียวกัน"""
    from .evaluate import kuncheva_index          # noqa: F401 ตรวจว่า import ได้

    n = len(pool)
    out: list[MethodConsistency] = []
    for k in k_values:
        if k >= n:
            raise SetupError(
                "K ({}) ต้องน้อยกว่าขนาดกลุ่ม ({})\n"
                "  ถ้าเลือกทั้งกลุ่ม สองชุดจะเหมือนกันเสมอ ค่าที่ได้ไม่มีความหมาย"
                .format(k, n))
        for i, method in enumerate(METHODS):
            idx, rbo, overlap, na, nb = _index_for(pool, method, k, seed + i,
                                                   rspi_variant_name)
            eff = min(na, nb) or 1
            out.append(MethodConsistency(
                method=method, k=int(k), overlap=overlap,
                raw_rate=overlap / eff, index=idx, rbo=rbo,
                structure_blind=method in STRUCTURE_BLIND,
                n_selected_a=na, n_selected_b=nb))
    return out


# ===========================================================================
# ผลต่างระหว่างวิธี พร้อมช่วงความเชื่อมั่น
# ===========================================================================

def percentile_interval(point: float, samples: Sequence[float]):
    """
    ช่วงความเชื่อมั่น 95% จากควอนไทล์ของตัวอย่าง bootstrap

    ใช้ได้ก็ต่อเมื่อแต่ละรอบประมาณค่าตัวเดียวกับที่รายงาน ซึ่งในที่นี้
    แปลว่าขนาดกลุ่มต้องเท่าเดิมทุกรอบ เพราะดัชนี Kuncheva ขึ้นกับขนาดกลุ่ม
    ดู paired_index_delta ว่าทำไมจึงเก็บตัวซ้ำไว้
    """
    from .evaluate import Interval

    arr = np.asarray(list(samples), dtype=float)
    arr = arr[~np.isnan(arr)]
    if arr.size == 0:
        return Interval(float(point), float("nan"), float("nan"), 0)
    q_lo, q_hi = np.percentile(arr, [2.5, 97.5])
    return Interval(float(point), float(2 * point - q_hi),
                    float(2 * point - q_lo), int(arr.size))


def paired_index_delta(pool: Pool, method_a: str, method_b: str, k: int,
                       rounds: int = 1000, seed: int = 42,
                       rspi_variant_name: str | None = None):
    """
    ผลต่างของดัชนีระหว่างสองวิธี พร้อมช่วงความเชื่อมั่น 95% แบบจับคู่

    🔴 สุ่มกลุ่มชุดเดียวกันให้ทั้งสองวิธีในแต่ละรอบ
    ------------------------------------------------------------------
    ถ้าสุ่มคนละชุด ความผันผวนที่มาจากองค์ประกอบของคลังจะไม่หักล้างกัน
    ช่วงที่ได้จะกว้างเกินจริง แล้วจะสรุปว่า "ไม่ต่าง" ทั้งที่ต่างจริง
    เป็นวิธีเดียวกับที่ข้อเสนอข้อ 7.2 กำหนดไว้

    สิ่งที่สุ่มคือ "คลังจะประกอบด้วยโมเลกุลตัวไหนบ้าง" ซึ่งเป็นความไม่แน่นอน
    ที่เราสนใจจริง ๆ เพราะคลังนี้มาจากการสร้างด้วย CReM ครั้งเดียว
    ถ้าสร้างใหม่จะได้โมเลกุลคนละชุด

    ข้อจำกัดที่ต้องเขียนในรายงาน: สุ่มแบบคืนที่แล้วตัดตัวซ้ำออก
    แต่ละรอบจึงใช้โมเลกุลประมาณ 63% ของคลัง ช่วงที่ได้จึงกว้างกว่าความจริง
    เล็กน้อย ซึ่งเป็นทิศที่ปลอดภัยสำหรับการกล่าวอ้าง
    """
    from .evaluate import Interval

    n = len(pool)
    point = (_index_for(pool, method_a, k, seed, rspi_variant_name)[0]
             - _index_for(pool, method_b, k, seed, rspi_variant_name)[0])
    if method_a == method_b:
        return Interval(0.0, 0.0, 0.0, n)

    rng = np.random.default_rng(seed)
    diffs: list[float] = []
    for r in range(rounds):
        # 🔴 เก็บตัวซ้ำไว้ ไม่ตัดออก
        # ถ้าตัดตัวซ้ำ แต่ละรอบจะเหลือกลุ่มประมาณ 63% ของเดิม และดัชนี
        # Kuncheva ขึ้นกับขนาดกลุ่มโดยตรง แต่ละรอบจึงประมาณค่าคนละตัว
        # กับค่าที่รายงาน ช่วงที่ได้เลยไม่ครอบค่ากลางของตัวเอง
        draw = rng.choice(n, size=n, replace=True)
        sub = pool.subset(draw)
        da = _index_for(sub, method_a, k, seed + r, rspi_variant_name)[0]
        db = _index_for(sub, method_b, k, seed + r, rspi_variant_name)[0]
        if not (np.isnan(da) or np.isnan(db)):
            diffs.append(da - db)

    return percentile_interval(point, diffs)


# ===========================================================================
# รายงาน
# ===========================================================================

@dataclass
class Delta:
    k: int
    other: str
    value: float
    lo: float
    hi: float

    @property
    def decided(self) -> bool:
        """ช่วงไม่คร่อมศูนย์"""
        return not (self.lo <= 0.0 <= self.hi)

    @property
    def on_the_edge(self) -> bool:
        """
        🔴 ขอบของช่วงอยู่ชิดศูนย์จนคำตัดสินไม่เสถียร

        ดัชนี Kuncheva เป็นค่าไม่ต่อเนื่อง เพราะจำนวนที่ซ้ำกันเป็นจำนวนเต็ม
        ขอบล่างจึงตกที่ศูนย์พอดีบ่อยมาก และคำว่า "ต่างกัน" กับ "ไม่ต่าง"
        สลับกันได้เพียงเพราะเปลี่ยนจำนวนรอบ bootstrap
        """
        import math
        if math.isnan(self.lo) or math.isnan(self.hi):
            return False
        return min(abs(self.lo), abs(self.hi)) < EDGE_TOLERANCE

    @property
    def covers_point(self) -> bool:
        """
        🔴 ช่วงต้องครอบค่ากลางของตัวเอง

        ถ้าไม่ครอบ แปลว่า bootstrap ประมาณค่าคนละตัวกับที่รายงาน
        ซึ่งเคยเกิดขึ้นจริงแล้วเมื่อ 2 ธ.ค. 2569 และเกือบรายงานออกไป
        เก็บไว้เป็นตาข่ายรองแม้จะแก้ต้นเหตุไปแล้ว
        """
        import math
        if math.isnan(self.lo) or math.isnan(self.hi):
            return True
        return self.lo <= self.value <= self.hi


@dataclass
class ConsistencyReport:
    target: str = "VEGFR2"
    receptor_a: str = ""
    receptor_b: str = ""
    n_pool: int = 0
    k_values: list[int] = field(default_factory=list)
    rows: list[MethodConsistency] = field(default_factory=list)
    deltas: list[Delta] = field(default_factory=list)
    structure_rho: float = float("nan")
    n_pass_a: int = 0
    n_pass_b: int = 0
    n_pass_both: int = 0
    rounds: int = 0
    notes: list[str] = field(default_factory=list)

    def summary(self) -> str:
        L = ["สมมติฐาน 3.2 — อันดับคงเส้นคงวาแค่ไหนเมื่อเปลี่ยนโครงสร้างโปรตีน", ""]
        L += ["  {:<34}{}".format("เป้าหมาย", self.target),
              "  {:<34}{} เทียบ {}".format("โครงสร้างสองชุด",
                                           self.receptor_a, self.receptor_b),
              "  {:<34}{:,}".format("ผู้สมัครในกลุ่ม", self.n_pool),
              "  {:<34}{:+.3f}".format("Spearman ของเปอร์เซ็นไทล์ VEGFR2",
                                       self.structure_rho),
              "  {:<34}{:,} / {:,} ร่วมกัน {:,}".format(
                  "ผ่านเงื่อนไข (ชุด A / ชุด B)",
                  self.n_pass_a, self.n_pass_b, self.n_pass_both), ""]

        L += ["-" * 78, "",
              "  ดัชนี Kuncheva — หักค่าที่บังเอิญซ้ำกันออกแล้ว",
              "  +1 = เหมือนกันทุกตัว · 0 = เท่ากับการสุ่ม · ติดลบ = แย่กว่าสุ่ม", ""]
        head = "  {:<34}".format("วิธี") + "".join(
            "{:>12}".format("K=" + str(k)) for k in self.k_values)
        L += [head, ""]
        for method in METHODS:
            cells = []
            for k in self.k_values:
                r = next((x for x in self.rows
                          if x.method == method and x.k == k), None)
                cells.append("{:>12}".format(
                    "-" if r is None else "{:+.3f}".format(r.index)))
            mark = "  ⚠" if method in STRUCTURE_BLIND else ""
            L.append("  {:<34}{}{}".format(
                METHOD_LABELS[method], "".join(cells), mark))

        L += ["", "-" * 78, "",
              "  Rank-Biased Overlap (RBO, p=0.9) — เห็น 'ตำแหน่ง' ที่ Kuncheva",
              "  มองไม่เห็น สมาชิกชุดเดียวกันแต่สลับอันดับกัน Kuncheva ให้เต็ม",
              "  แต่ RBO ต่ำ (Webber, Moffat & Zobel 2010)", ""]
        L += [head, ""]
        for method in METHODS:
            cells = []
            for k in self.k_values:
                r = next((x for x in self.rows
                          if x.method == method and x.k == k), None)
                cells.append("{:>12}".format(
                    "-" if r is None or r.rbo != r.rbo
                    else "{:.3f}".format(r.rbo)))
            mark = "  ⚠" if method in STRUCTURE_BLIND else ""
            L.append("  {:<34}{}{}".format(
                METHOD_LABELS[method], "".join(cells), mark))

        if any(r.structure_blind for r in self.rows):
            L += ["",
                  "  ⚠ วิธีนี้ไม่ได้ใช้คะแนน VEGFR2 เลย อันดับจึงไม่ขยับเมื่อเปลี่ยน",
                  "    โครงสร้าง และได้ +1.000 โดยอัตโนมัติ",
                  "    🔴 ห้ามอ่านว่าชนะ — ไม่ใช่เพราะเสถียร แต่เพราะหูหนวก",
                  "    ต้องอ่านคู่กับ Recall@K เสมอ"]

        if self.deltas:
            L += ["", "-" * 78, "",
                  "  ผลต่างจากวิธีของเรา — bootstrap แบบจับคู่ {} รอบ"
                  .format(self.rounds),
                  "  บวก = วิธีของเราคงเส้นคงวากว่า", ""]
            L.append("  {:<30}{:>8}{:>26}{:>12}".format(
                "เทียบกับ", "K", "ผลต่าง [95% CI]", "สรุป"))
            L.append("")
            for d in self.deltas:
                mark = "⚠ " if d.other in STRUCTURE_BLIND else ""
                L.append("  {:<30}{:>8}{:>26}{:>12}".format(
                    mark + METHOD_LABELS[d.other], d.k,
                    "{:+.3f} [{:+.3f}, {:+.3f}]".format(d.value, d.lo, d.hi),
                    "ต่างกัน" if d.decided else "ไม่ต่าง"))

            win = [d for d in self.deltas if d.decided and d.value > 0]
            lose = [d for d in self.deltas if d.decided and d.value < 0]
            L += ["",
                  "  วิธีของเราคงเส้นคงวากว่าอย่างมีนัยสำคัญ: {} / {} คู่"
                  .format(len(win), len(self.deltas))]

            # 🔴 แยกออกมาให้ชัด เพราะคู่ที่แพ้ทั้งหมดเป็นวิธีที่ไม่ใช้ VEGFR2
            # ถ้าไม่แยก ตัวเลขรวมจะอ่านเหมือนวิธีเราแพ้ครึ่งหนึ่ง
            # ทั้งที่แพ้เฉพาะวิธีที่ได้คะแนนเต็มมาฟรี ๆ
            fair = [d for d in self.deltas if d.other not in STRUCTURE_BLIND]
            if fair:
                fw = [d for d in fair if d.decided and d.value > 0]
                fl = [d for d in fair if d.decided and d.value < 0]
                L += ["",
                      "  เทียบเฉพาะวิธีที่ใช้คะแนน VEGFR2 จริง ({} คู่)"
                      .format(len(fair)),
                      "    ชนะ {} · เสมอ {} · แพ้ {}".format(
                          len(fw), len(fair) - len(fw) - len(fl), len(fl))]
            if lose:
                L.append("  🔴 แพ้อย่างมีนัยสำคัญ: {} คู่".format(len(lose)))
                for d in lose:
                    L.append("      {} ที่ K={}".format(
                        METHOD_LABELS[d.other], d.k))
            if len(win) < len(self.deltas):
                L += ["",
                      "  สมมติฐาน 3.2 กำหนดว่าต้องคงเส้นคงวากว่าทั้งห้าวิธี",
                      "  🔴 ผลที่ได้ยังไม่ครบตามนั้น ต้องรายงานตามจริง"]

        # 🔴 นับทั้งคู่ที่ตัดสินว่า "ต่างกัน" และ "ไม่ต่าง"
        # ทั้งสองฝั่งพลิกได้เท่ากันเมื่อขอบอยู่ชิดศูนย์ ถ้านับเฉพาะฝั่งที่ชนะ
        # จะพลาดคู่ที่ตอนนี้ขึ้นว่าเสมอ แต่รอบหน้าอาจกลายเป็นชนะ
        edge = [d for d in self.deltas if d.on_the_edge]
        if edge:
            L += ["",
                  "  ⚖ คำตัดสิน {} คู่ ติดขอบ — ขอบของช่วงอยู่ชิดศูนย์มาก"
                  .format(len(edge)),
                  "    ดัชนีนี้เป็นค่าไม่ต่อเนื่อง ขอบล่างจึงตกที่ศูนย์พอดีบ่อย",
                  "    รันด้วยจำนวนรอบต่างกันแล้วคำว่าต่างกัน/ไม่ต่างสลับได้",
                  "    🔴 ห้ามเขียนในเล่มว่าชนะกี่คู่โดยไม่บอกข้อนี้",
                  "    ข้อความที่มั่นคงกว่าคือ ค่ากลางเป็นบวกทุกคู่ และไม่แพ้สักคู่"]

        bad = [d for d in self.deltas if not d.covers_point]
        if bad:
            L += ["", "  🔴 ช่วงความเชื่อมั่น {} คู่ไม่ครอบค่ากลางของตัวเอง"
                  .format(len(bad)),
                  "     ตัวเลขชุดนี้เชื่อไม่ได้ ห้ามนำไปรายงาน", ""]
            for d in bad:
                L.append("      {} K={}  {:+.3f} ไม่อยู่ใน [{:+.3f}, {:+.3f}]"
                         .format(d.other, d.k, d.value, d.lo, d.hi))

        for note in self.notes:
            L.append("  " + note)
        return "\n".join(L)


def build_pool(db, config: Mapping[str, Any]) -> tuple[Pool, str, str]:
    """อ่านคะแนนของโครงสร้างทั้งสองชุดมาเป็นกลุ่มเดียวกัน"""
    from .baselines import add_tanimoto
    from .rank_results import build_ranking

    receptors = config.get("receptors") or {}

    def pick(which: int) -> str | None:
        for name, rec in receptors.items():
            if rec.get("target") == "VEGFR2" and int(rec.get("set", 0)) == which:
                return name
        return None

    a_name, b_name = pick(1), pick(2)
    if not a_name or not b_name:
        raise SetupError(
            "ต้องมีโครงสร้าง VEGFR2 สองชุดจึงจะวัดความคงเส้นคงวาได้\n"
            "  ชุดที่ 1: {}\n  ชุดที่ 2: {}\n"
            "  ดู docs/เตรียม_receptor_ใหม่.md".format(a_name, b_name))

    rows_a, rep = build_ranking(db, config)
    swapped = json.loads(json.dumps(
        {k: v for k, v in config.items() if k != "receptors"}))
    swapped["receptors"] = dict(receptors)
    swapped["receptors"][a_name] = {**receptors[a_name], "set": 99}
    swapped["receptors"][b_name] = {**receptors[b_name], "set": 1}
    rows_b, _ = build_ranking(db, swapped)

    by_b = {r["molecule_id"]: r for r in rows_b}
    shared = [r for r in rows_a
              if r.get("source") != "reference" and r["molecule_id"] in by_b]
    if not shared:
        raise SetupError("ไม่มีโมเลกุลที่มีคะแนนครบทั้งสองชุดโครงสร้าง")

    enriched = add_tanimoto(shared, config)
    pool = Pool(
        ids=np.array([int(r["molecule_id"]) for r in enriched]),
        craf=np.array([float(r["percentile_craf"]) for r in enriched]),
        vegfr2_a=np.array([float(r["percentile_vegfr2"]) for r in enriched]),
        vegfr2_b=np.array([float(by_b[r["molecule_id"]]["percentile_vegfr2"])
                           for r in enriched]),
        tanimoto=np.array([float(r["tanimoto"]) for r in enriched]),
        sora_craf=float(rep.sorafenib_percentile_craf),
        sora_vegfr2=float(rep.sorafenib_percentile_vegfr2))
    return pool, a_name, b_name


def build_report(db, config: Mapping[str, Any],
                 rounds: int | None = None) -> ConsistencyReport:
    from scipy.stats import spearmanr

    acfg = config["analysis"]
    k_values = [int(k) for k in acfg["k_values"]]
    n_rounds = int(rounds if rounds is not None else acfg["bootstrap_rounds"])
    seed = int(acfg["random_seed"])

    pool, a_name, b_name = build_pool(db, config)
    pa, pb = pool.passes(pool.vegfr2_a), pool.passes(pool.vegfr2_b)

    rep = ConsistencyReport(
        receptor_a=a_name, receptor_b=b_name, n_pool=len(pool),
        k_values=k_values, rounds=n_rounds,
        structure_rho=float(spearmanr(pool.vegfr2_a, pool.vegfr2_b).statistic),
        n_pass_a=int(pa.sum()), n_pass_b=int(pb.sum()),
        n_pass_both=int((pa & pb).sum()))

    rspi_variant_name = (acfg.get("rspi") or {}).get("variant")
    rep.rows = consistency_table(pool, k_values, seed=seed,
                                 rspi_variant_name=rspi_variant_name)

    for k in k_values:
        for i, other in enumerate(m for m in METHODS if m != OUR_METHOD):
            iv = paired_index_delta(pool, OUR_METHOD, other, k,
                                    rounds=n_rounds, seed=seed + i,
                                    rspi_variant_name=rspi_variant_name)
            rep.deltas.append(Delta(k=k, other=other, value=iv.value,
                                    lo=iv.lo, hi=iv.hi))
    return rep


def main(argv: Sequence[str] | None = None) -> int:
    from .db import Database, load_config

    ap = argparse.ArgumentParser(
        prog="python -m src.cli consistency",
        description="สมมติฐาน 3.2 — ความคงเส้นคงวาของอันดับข้ามโครงสร้างโปรตีน")
    ap.add_argument("--config", default="config/config.yaml")
    ap.add_argument("--rounds", type=int,
                    help="จำนวนรอบ bootstrap (ไม่ระบุ = ตาม config)")
    ap.add_argument("--out", default="data/processed/consistency.json")
    args = ap.parse_args(list(argv) if argv is not None else None)

    config = load_config(args.config)
    db = Database(config["paths"]["database"], config=config)
    db.init_schema()

    try:
        rep = build_report(db, config, args.rounds)
    except SetupError as exc:
        print("ยังทำขั้นตอนนี้ไม่ได้\n{}\n{}".format("-" * 62, exc),
              file=sys.stderr)
        return 1

    print("=" * 78)
    print(rep.summary())
    print("=" * 78)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "target": rep.target, "receptor_a": rep.receptor_a,
        "receptor_b": rep.receptor_b, "n_pool": rep.n_pool,
        "k_values": rep.k_values, "rounds": rep.rounds,
        "structure_rho": rep.structure_rho,
        "n_pass_a": rep.n_pass_a, "n_pass_b": rep.n_pass_b,
        "n_pass_both": rep.n_pass_both,
        "structure_blind": sorted(STRUCTURE_BLIND),
        "rows": [asdict(r) for r in rep.rows],
        "deltas": [asdict(d) for d in rep.deltas],
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nเขียนผลแล้ว -> {}".format(out))
    return 0


if __name__ == "__main__":                                 # pragma: no cover
    sys.exit(main())
