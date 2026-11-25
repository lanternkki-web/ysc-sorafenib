# -*- coding: utf-8 -*-
"""
mmp.py — ตอนที่ 11: การแทนที่หมู่ไหนทำให้ดีขึ้น (Matched Molecular Pairs)

ทำไมต้องมีไฟล์นี้
---------------------------------------------------------------------------
ตอนที่ 8-10 ตอบว่า "โมเลกุลไหนดี" แต่ไม่ได้ตอบว่า "ทำไมถึงดี"
ซึ่งเป็นคำถามที่นักเคมีถามจริง ๆ เวลาจะออกแบบโมเลกุลรุ่นถัดไป

MMP ตอบคำถามนั้นโดยหาคู่โมเลกุลที่ **ต่างกันแค่จุดเดียว** แล้วดูว่า
การเปลี่ยนจุดนั้นทำให้คะแนนขยับไปทางไหน เช่น

    เปลี่ยน H เป็น F ที่ตำแหน่งนี้  ->  RSPI เพิ่มเฉลี่ย 4.2 จาก 37 คู่

ข้อดีคือ **ไม่ต้อง dock เพิ่มเลยสักงาน** ใช้คะแนนที่มีอยู่แล้วทั้งหมด

🔴 กับดักที่ต้องกันสามข้อ
---------------------------------------------------------------------------
1. **จำนวนคู่ระเบิด** ทุกโมเลกุลในไลบรารีใช้แกน diaryl urea ร่วมกัน
   ถ้าจับคู่ทุกกลุ่มโดยไม่จำกัด จะได้ 7 ล้านคู่ (วัดจริงแล้ว)
   -> จำกัดขนาดกลุ่ม และบังคับว่าส่วนที่เปลี่ยนต้องเล็กกว่าโมเลกุลพอสมควร

2. **ทิศของการแทนที่** คู่หนึ่งคู่ให้ได้ทั้ง A->B และ B->A ซึ่งเป็นคนละ
   เครื่องหมายกัน ถ้าไม่กำหนดทิศให้คงที่ ค่าเฉลี่ยจะกลายเป็นศูนย์เสมอ
   -> เรียงชื่อหมู่แล้วกำหนดทิศตายตัว

3. **การทดสอบหลายครั้งพร้อมกัน** ถ้าดูการแทนที่หลายพันแบบ จะมีบางแบบ
   ที่ดูดีเพราะบังเอิญ -> ต้องมีจำนวนคู่ขั้นต่ำ และรายงานว่าดูไปกี่แบบ

ใช้งาน
---------------------------------------------------------------------------
    python -m src.cli mmp
"""

from __future__ import annotations

import argparse
import csv
import statistics
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from .errors import SetupError

ATTACHMENT = "[*:1]"


@dataclass
class Pair:
    """คู่โมเลกุลที่ต่างกันแค่หมู่เดียว"""
    constant: str
    from_r: str
    to_r: str
    from_id: Any
    to_id: Any
    delta_rspi: float
    delta_craf: float
    delta_vegfr2: float


@dataclass
class Transformation:
    """การแทนที่หนึ่งแบบ สรุปจากทุกคู่ที่พบ"""
    from_r: str
    to_r: str
    n_pairs: int
    median_rspi: float
    mean_rspi: float
    median_craf: float
    median_vegfr2: float
    frac_improved: float          # สัดส่วนคู่ที่ RSPI ดีขึ้น
    n_constants: int              # พบในกี่บริบทที่ต่างกัน
    p_value: float = float("nan")      # จากการสุ่มสับ (permutation)
    q_value: float = float("nan")      # หลังแก้การทดสอบหลายครั้ง (BH)

    @property
    def significant(self) -> bool:
        return self.q_value == self.q_value and self.q_value < 0.05

    @property
    def label(self) -> str:
        return "{} >> {}".format(self.from_r, self.to_r)


@dataclass
class MmpReport:
    n_molecules: int = 0
    n_fragmented: int = 0
    n_groups: int = 0
    n_groups_truncated: int = 0
    n_pairs: int = 0
    n_transformations: int = 0
    n_reported: int = 0
    min_pairs: int = 0
    permutation_rounds: int = 0
    transformations: list[Transformation] = field(default_factory=list)

    @property
    def resolution_floor(self) -> float:
        """q ที่ต่ำที่สุดที่เป็นไปได้จากจำนวนรอบสุ่มที่ใช้"""
        if self.permutation_rounds <= 0 or self.n_reported <= 0:
            return float("nan")
        return self.n_reported / (self.permutation_rounds + 1)


# ===========================================================================
# การตัดโมเลกุล
# ===========================================================================

def heavy_atoms(smiles: str) -> int:
    """นับอะตอมหนัก โดยไม่นับจุดต่อ [*:1]"""
    from rdkit import Chem

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return 0
    return sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() > 1)


def fragment_molecule(
    smiles: str, max_variable_fraction: float
) -> list[tuple[str, str]]:
    """
    ตัดโมเลกุลหนึ่งครั้ง คืนคู่ (ส่วนคงที่, ส่วนที่เปลี่ยน)

    🔴 บังคับว่าส่วนที่เปลี่ยนต้องเล็กกว่าโมเลกุลตามสัดส่วนที่กำหนด
    ถ้าไม่บังคับ การตัดครึ่งโมเลกุลจะถูกนับเป็น "การแทนที่หมู่" ด้วย
    ซึ่งไม่มีความหมายทางเคมี — ไม่มีใครเรียกการเปลี่ยนครึ่งโมเลกุล
    ว่าเป็นการแทนที่หมู่ และกลุ่มพวกนี้เองที่ทำให้จำนวนคู่ระเบิด
    """
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdMMPA

    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return []
    total = sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() > 1)
    if total == 0:
        return []

    out: list[tuple[str, str]] = []
    try:
        cuts = rdMMPA.FragmentMol(mol, maxCuts=1, resultsAsMols=False)
    except Exception:                      # pragma: no cover
        return []

    for _core, frags in cuts:
        parts = [p for p in (frags or "").split(".") if p]
        if len(parts) != 2:
            continue
        a, b = parts
        # ชิ้นเล็กคือส่วนที่เปลี่ยน ชิ้นใหญ่คือบริบทที่คงที่
        variable, constant = (a, b) if heavy_atoms(a) <= heavy_atoms(b) else (b, a)
        if heavy_atoms(variable) > total * max_variable_fraction:
            continue
        out.append((constant, variable))
    return out


# ===========================================================================
# การจับคู่
# ===========================================================================

def build_index(
    rows: Sequence[Mapping[str, Any]], config: Mapping[str, Any]
) -> tuple[dict[str, list[tuple[Any, str]]], int]:
    """
    จัดกลุ่มโมเลกุลตามส่วนคงที่ คืน (ดัชนี, จำนวนที่ตัดสำเร็จ)
    """
    mcfg = config["mmp"]
    max_frac = float(mcfg["max_variable_fraction"])

    index: dict[str, list[tuple[Any, str]]] = defaultdict(list)
    n_ok = 0
    for r in rows:
        pieces = fragment_molecule(str(r["smiles"]), max_frac)
        if pieces:
            n_ok += 1
        for constant, variable in pieces:
            index[constant].append((r["molecule_id"], variable))
    return dict(index), n_ok


def find_pairs(
    index: Mapping[str, Sequence[tuple[Any, str]]],
    props: Mapping[Any, Mapping[str, float]],
    config: Mapping[str, Any],
) -> tuple[list[Pair], int]:
    """
    หาคู่ที่ต่างกันแค่หมู่เดียว คืน (รายการคู่, จำนวนกลุ่มที่ถูกตัดทอน)

    🔴 ทิศของการแทนที่กำหนดด้วยการเรียงชื่อหมู่
    ถ้าไม่กำหนด คู่เดียวกันจะถูกนับเป็นทั้ง A->B และ B->A ซึ่งหักล้างกันพอดี
    แล้วค่าเฉลี่ยของทุกการแทนที่จะกลายเป็นศูนย์เสมอ ดูเหมือนไม่มีผลอะไรเลย
    """
    mcfg = config["mmp"]
    cap = int(mcfg["max_group_size"])

    pairs: list[Pair] = []
    truncated = 0
    for constant, members in index.items():
        if len(members) < 2:
            continue
        if len(members) > cap:
            truncated += 1
            # ตัดทอนแบบคงที่ เรียงตามรหัสโมเลกุล เพื่อให้รันซ้ำได้ผลเดิม
            members = sorted(members, key=lambda m: (str(m[0]), m[1]))[:cap]

        for i in range(len(members)):
            id_a, r_a = members[i]
            for j in range(i + 1, len(members)):
                id_b, r_b = members[j]
                if r_a == r_b:
                    continue
                if id_a == id_b:
                    continue
                # ทิศตายตัว: หมู่ที่เรียงก่อนเป็นต้นทางเสมอ
                if r_a <= r_b:
                    src, dst, src_id, dst_id = r_a, r_b, id_a, id_b
                else:
                    src, dst, src_id, dst_id = r_b, r_a, id_b, id_a

                pa, pb = props.get(src_id), props.get(dst_id)
                if pa is None or pb is None:
                    continue
                pairs.append(Pair(
                    constant=constant, from_r=src, to_r=dst,
                    from_id=src_id, to_id=dst_id,
                    delta_rspi=pb["rspi"] - pa["rspi"],
                    delta_craf=pb["percentile_craf"] - pa["percentile_craf"],
                    delta_vegfr2=pb["percentile_vegfr2"] - pa["percentile_vegfr2"],
                ))
    return pairs, truncated


def null_medians(
    all_deltas: Sequence[float], sizes: Iterable[int], rounds: int, seed: int
) -> dict[int, list[float]]:
    """
    การกระจายของค่ามัธยฐานที่ได้จากการ "สุ่มหยิบคู่มา n คู่" สำหรับแต่ละ n

    🔴 นี่คือหัวใจของการตอบว่า "ดีเพราะหมู่นั้นจริง หรือดีเพราะบังเอิญ"

    การแทนที่ที่มีแค่ 5 คู่ จะมีค่ามัธยฐานแกว่งมากโดยธรรมชาติ
    ถ้าดูการแทนที่เป็นหมื่นแบบแล้วหยิบแบบที่สุดโต่งที่สุดมารายงาน
    จะได้ตัวเลขที่ดูน่าตื่นเต้นเสมอ แม้ไม่มีผลอะไรจริงเลย

    คำนวณครั้งเดียวต่อขนาด n เพราะการแทนที่ที่มีจำนวนคู่เท่ากัน
    ใช้การกระจายชุดเดียวกันได้ ประหยัดเวลาไปมาก
    """
    import random as _random

    rng = _random.Random(seed)
    n_total = len(all_deltas)
    out: dict[int, list[float]] = {}
    for n in sorted(set(sizes)):
        if n < 1 or n_total < 1:
            continue
        draws = []
        for _ in range(rounds):
            sample = [all_deltas[rng.randrange(n_total)] for _ in range(n)]
            draws.append(statistics.median(sample))
        draws.sort()
        out[n] = draws
    return out


def empirical_p(value: float, null: Sequence[float]) -> float:
    """
    สัดส่วนของค่าสุ่มที่สุดโต่งเท่าหรือมากกว่าค่าที่สังเกตได้ (สองหาง)

    บวก 1 ทั้งเศษและส่วน เพื่อไม่ให้ได้ p = 0 ซึ่งเป็นไปไม่ได้
    จากการสุ่มจำนวนจำกัด การรายงาน p = 0 จะเกินจริงเสมอ
    """
    if not null:
        return float("nan")
    center = statistics.median(null)
    observed = abs(value - center)
    extreme = sum(1 for d in null if abs(d - center) >= observed)
    return (extreme + 1) / (len(null) + 1)


def benjamini_hochberg(p_values: Sequence[float]) -> list[float]:
    """
    แก้ค่า p สำหรับการทดสอบหลายครั้งพร้อมกัน (false discovery rate)

    ใช้ BH ไม่ใช่ Bonferroni เพราะ Bonferroni เข้มเกินไปสำหรับการสำรวจ
    แบบนี้ จะตัดทุกอย่างทิ้งจนไม่เหลืออะไรให้ดู ส่วน BH ควบคุมสัดส่วน
    ของผลบวกลวงในสิ่งที่รายงาน ซึ่งตรงกับคำถามที่เราสนใจมากกว่า
    """
    n = len(p_values)
    if n == 0:
        return []
    order = sorted(range(n), key=lambda i: p_values[i])
    q = [0.0] * n
    prev = 1.0
    for rank, i in enumerate(reversed(order), start=1):
        k = n - rank + 1
        value = min(prev, p_values[i] * n / k)
        q[i] = value
        prev = value
    return q


def summarize(
    pairs: Iterable[Pair], min_pairs: int,
    rounds: int = 0, seed: int = 42,
) -> tuple[list[Transformation], int]:
    """
    สรุปผลต่อการแทนที่หนึ่งแบบ คืน (ที่ผ่านเกณฑ์, จำนวนแบบทั้งหมด)

    ใช้ median เป็นค่าหลัก เพราะกระจายของ ΔRSPI มีหางยาว
    และรายงาน frac_improved ด้วย เพราะ "ดีขึ้น 80% ของคู่" ตีความง่ายกว่า
    ค่าเฉลี่ยที่อาจถูกลากด้วยคู่เดียวที่ผิดปกติ
    """
    buckets: dict[tuple[str, str], list[Pair]] = defaultdict(list)
    buckets_all: list[Pair] = []
    for p in pairs:
        buckets[(p.from_r, p.to_r)].append(p)
        buckets_all.append(p)

    out: list[Transformation] = []
    for (src, dst), group in buckets.items():
        if len(group) < min_pairs:
            continue
        deltas = [p.delta_rspi for p in group]
        out.append(Transformation(
            from_r=src, to_r=dst, n_pairs=len(group),
            median_rspi=statistics.median(deltas),
            mean_rspi=statistics.fmean(deltas),
            median_craf=statistics.median([p.delta_craf for p in group]),
            median_vegfr2=statistics.median([p.delta_vegfr2 for p in group]),
            frac_improved=sum(1 for d in deltas if d > 0) / len(deltas),
            n_constants=len({p.constant for p in group}),
        ))
    # ---- ทดสอบว่าเกินความบังเอิญไหม ----
    if rounds > 0 and out:
        all_deltas = [p.delta_rspi for p in buckets_all]
        nulls = null_medians(all_deltas, [t.n_pairs for t in out], rounds, seed)
        for t in out:
            t.p_value = empirical_p(t.median_rspi, nulls.get(t.n_pairs, []))
        q = benjamini_hochberg([t.p_value for t in out])
        for t, value in zip(out, q):
            t.q_value = value

    out.sort(key=lambda t: (-t.median_rspi, t.label))
    return out, len(buckets)


# ===========================================================================
# การอ่านข้อมูลและรายงาน
# ===========================================================================

REQUIRED = ("molecule_id", "smiles", "rspi",
            "percentile_craf", "percentile_vegfr2")


def read_ranking(path: str | Path) -> list[dict[str, Any]]:
    """อ่านตารางอันดับที่ตอนที่ 8 สร้างไว้"""
    p = Path(path)
    if not p.exists():
        raise SetupError(
            "ไม่พบไฟล์ {}\n"
            "  สร้างก่อนด้วย: python -m src.cli rank".format(p))
    with open(p, newline="", encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise SetupError("ไฟล์ {} ว่าง".format(p))
    missing = [c for c in REQUIRED if c not in rows[0]]
    if missing:
        raise SetupError(
            "ไฟล์ {} ขาดคอลัมน์ {} — ต้องมาจากขั้นตอน rank"
            .format(p, ", ".join(missing)))

    out = []
    for r in rows:
        try:
            out.append({
                "molecule_id": r["molecule_id"],
                "smiles": r["smiles"],
                "rspi": float(r["rspi"]),
                "percentile_craf": float(r["percentile_craf"]),
                "percentile_vegfr2": float(r["percentile_vegfr2"]),
            })
        except (TypeError, ValueError):
            continue
    return out


def run_mmp(
    rows: Sequence[Mapping[str, Any]], config: Mapping[str, Any]
) -> tuple[MmpReport, list[Pair]]:
    """เดินทั้งกระบวนการ คืน (รายงาน, คู่ทั้งหมด)"""
    mcfg = config["mmp"]
    min_pairs = int(mcfg["min_pairs"])

    report = MmpReport(n_molecules=len(rows), min_pairs=min_pairs,
                       permutation_rounds=int(mcfg["permutation_rounds"]))
    index, n_ok = build_index(rows, config)
    report.n_fragmented = n_ok
    report.n_groups = len(index)

    props = {r["molecule_id"]: r for r in rows}
    pairs, truncated = find_pairs(index, props, config)
    report.n_pairs = len(pairs)
    report.n_groups_truncated = truncated

    transformations, n_total = summarize(
        pairs, min_pairs,
        rounds=int(mcfg["permutation_rounds"]),
        seed=int(config["analysis"]["random_seed"]))
    report.transformations = transformations
    report.n_transformations = n_total
    report.n_reported = len(transformations)
    return report, pairs


def format_report(report: MmpReport, top: int = 15) -> str:
    lines = ["=" * 78,
             "ตอนที่ 11 — การแทนที่หมู่ไหนทำให้เลือกจำเพาะดีขึ้น",
             "=" * 78, "",
             "  {:<46}{:>10,}".format("โมเลกุลที่อ่านมา", report.n_molecules),
             "  {:<46}{:>10,}".format("ตัดได้สำเร็จ", report.n_fragmented),
             "  {:<46}{:>10,}".format("บริบทที่คงที่ (constant)", report.n_groups),
             "  {:<46}{:>10,}".format("คู่ที่ต่างกันแค่หมู่เดียว", report.n_pairs),
             "  {:<46}{:>10,}".format("รูปแบบการแทนที่ทั้งหมด",
                                      report.n_transformations),
             "  {:<46}{:>10,}".format(
                 "ที่มีคู่ถึงเกณฑ์ ({} คู่ขึ้นไป)".format(report.min_pairs),
                 report.n_reported)]
    if report.n_groups_truncated:
        lines.append("  {:<46}{:>10,}".format(
            "บริบทที่ถูกตัดทอนเพราะใหญ่เกิน", report.n_groups_truncated))
    lines.append("")

    if not report.transformations:
        lines += ["ไม่มีการแทนที่แบบไหนที่มีคู่มากพอจะสรุปได้",
                  "ลองลด mmp.min_pairs ใน config ถ้าต้องการดูภาพรวม",
                  "=" * 78]
        return "\n".join(lines)

    best = report.transformations[:top]
    worst = report.transformations[-top:][::-1]

    def table(title: str, items: Sequence[Transformation]) -> list[str]:
        out = ["-" * 78, title, "",
               "  {:<30}{:>6}{:>9}{:>8}{:>7}{:>9}".format(
                   "การแทนที่", "คู่", "ΔRSPI", "ดีขึ้น", "บริบท", "q")]
        for t in items:
            mark = " *" if t.significant else "  "
            q_text = ("{:.3f}".format(t.q_value)
                      if t.q_value == t.q_value else "-")
            out.append("  {:<30}{:>6,}{:>9.2f}{:>7.0%}{:>7,}{:>7}{}".format(
                t.label[:30], t.n_pairs, t.median_rspi,
                t.frac_improved, t.n_constants, q_text, mark))
        out.append("")
        return out

    lines += table("การแทนที่ที่ทำให้ RSPI ดีขึ้นมากที่สุด", best)
    lines += table("การแทนที่ที่ทำให้ RSPI แย่ลงมากที่สุด", worst)

    n_sig = sum(1 for t in report.transformations if t.significant)
    floor = report.resolution_floor
    lines += [
        "-" * 78,
        "🔴 วิธีอ่านตารางนี้",
        "",
        "  q = ค่า p หลังแก้การทดสอบหลายครั้ง (Benjamini-Hochberg)",
        "      เครื่องหมาย * = q < 0.05 คือเกินความบังเอิญ",
        "  ในบรรดา {:,} รูปแบบที่รายงาน มี {:,} แบบที่ผ่านเกณฑ์นี้".format(
            report.n_reported, n_sig),
    ]
    if floor == floor and floor > 0.05:
        lines += [
            "",
            "  🔴 จำนวนรอบสุ่มไม่พอ — ผลข้างบนเชื่อไม่ได้",
            "",
            "     สุ่ม {:,} รอบ ทำให้ค่า p ต่ำสุดที่เป็นไปได้คือ {:.5f}".format(
                report.permutation_rounds, 1 / (report.permutation_rounds + 1)),
            "     เมื่อแก้การทดสอบ {:,} ครั้ง q ต่ำสุดจึงเป็น {:.3f}".format(
                report.n_reported, floor),
            "     ซึ่งเกิน 0.05 อยู่แล้ว **ไม่ว่าข้อมูลจะเป็นอย่างไร**",
            "",
            "     แปลว่า 'ไม่มีแบบไหนมีนัยสำคัญ' ข้างบนเป็นข้อจำกัดของการคำนวณ",
            "     ไม่ใช่ข้อสรุปเกี่ยวกับข้อมูล — ต้องตั้ง mmp.permutation_rounds",
            "     อย่างน้อย {:,} แล้วรันใหม่".format(
                int(report.n_reported / 0.05) + 1),
        ]

    lines += [
        "",
        "  ΔRSPI เป็นค่ามัธยฐาน ไม่ใช่ค่าเฉลี่ย เพราะการกระจายมีหางยาว",
        "  'ดีขึ้น' = สัดส่วนของคู่ที่ RSPI เพิ่มขึ้น ตีความง่ายกว่าค่าเฉลี่ย",
        "  'บริบท' = พบการแทนที่นี้ในโครงสร้างที่ต่างกันกี่แบบ",
        "           ยิ่งมาก ยิ่งน่าเชื่อว่าเป็นผลของหมู่เอง ไม่ใช่ของบริบทเดียว",
        "",
        "  ⚠️  ดูการแทนที่ทั้งหมด {:,} แบบ การที่บางแบบดูดีจึงอาจเป็นความบังเอิญ".format(
            report.n_transformations),
        "     ใช้เป็นข้อเสนอแนะสำหรับออกแบบรุ่นถัดไป ไม่ใช่ข้อสรุปที่พิสูจน์แล้ว",
        "     การยืนยันต้องสังเคราะห์และวัดฤทธิ์จริง",
        "",
        "  ⚠️  ค่านี้มาจากคะแนน docking ไม่ใช่ฤทธิ์ที่วัดจริง",
        "     จึงสืบทอดข้อจำกัดของ docking มาทั้งหมด",
        "=" * 78,
    ]
    return "\n".join(lines)


TRANSFORM_FIELDS = ["from_r", "to_r", "n_pairs", "median_delta_rspi",
                    "mean_delta_rspi", "median_delta_craf",
                    "median_delta_vegfr2", "frac_improved", "n_constants",
                    "p_value", "q_value"]

PAIR_FIELDS = ["constant", "from_r", "to_r", "from_id", "to_id",
               "delta_rspi", "delta_craf", "delta_vegfr2"]


def write_transformations(
    report: MmpReport, path: str | Path
) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=TRANSFORM_FIELDS)
        w.writeheader()
        for t in report.transformations:
            w.writerow({
                "from_r": t.from_r, "to_r": t.to_r, "n_pairs": t.n_pairs,
                "median_delta_rspi": round(t.median_rspi, 4),
                "mean_delta_rspi": round(t.mean_rspi, 4),
                "median_delta_craf": round(t.median_craf, 4),
                "median_delta_vegfr2": round(t.median_vegfr2, 4),
                "frac_improved": round(t.frac_improved, 4),
                "n_constants": t.n_constants,
                "p_value": round(t.p_value, 5) if t.p_value == t.p_value else "",
                "q_value": round(t.q_value, 5) if t.q_value == t.q_value else "",
            })
    return p


def write_pairs(pairs: Sequence[Pair], path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=PAIR_FIELDS)
        w.writeheader()
        for pair in pairs:
            w.writerow({
                "constant": pair.constant, "from_r": pair.from_r,
                "to_r": pair.to_r, "from_id": pair.from_id,
                "to_id": pair.to_id,
                "delta_rspi": round(pair.delta_rspi, 4),
                "delta_craf": round(pair.delta_craf, 4),
                "delta_vegfr2": round(pair.delta_vegfr2, 4),
            })
    return p


# ===========================================================================
# CLI
# ===========================================================================

def main(argv: Sequence[str] | None = None) -> int:
    from .db import load_config

    ap = argparse.ArgumentParser(
        prog="python -m src.cli mmp",
        description="ตอนที่ 11 — หาว่าการแทนที่หมู่ไหนทำให้เลือกจำเพาะดีขึ้น")
    ap.add_argument("--config", default="config/config.yaml")
    ap.add_argument("--ranking", default="data/processed/ranking.csv")
    ap.add_argument("--out", default="data/processed/mmp_transformations.csv")
    ap.add_argument("--pairs-out", default="data/processed/mmp_pairs.csv")
    ap.add_argument("--top", type=int, default=15,
                    help="แสดงกี่อันดับในรายงานบนหน้าจอ")
    args = ap.parse_args(list(argv) if argv is not None else None)

    config = load_config(args.config)
    try:
        rows = read_ranking(args.ranking)
    except SetupError as exc:
        print("ยังทำขั้นตอนนี้ไม่ได้: {}".format(exc), file=sys.stderr)
        return 1

    print("กำลังตัดโมเลกุล {:,} ตัว ...".format(len(rows)))
    report, pairs = run_mmp(rows, config)
    print()
    print(format_report(report, top=args.top))

    out = write_transformations(report, args.out)
    pairs_out = write_pairs(pairs, args.pairs_out)
    print()
    print("ไฟล์ที่เขียน")
    print("  {}  ({:,} รูปแบบ)".format(out, report.n_reported))
    print("  {}  ({:,} คู่)".format(pairs_out, report.n_pairs))
    return 0


if __name__ == "__main__":                                 # pragma: no cover
    sys.exit(main())
