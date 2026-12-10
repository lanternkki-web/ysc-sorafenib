# -*- coding: utf-8 -*-
"""
baselines.py — ตอนที่ 9: วิธีเปรียบเทียบ 5 วิธี

ทำไมต้องมีไฟล์นี้
---------------------------------------------------------------------------
การบอกว่า "วิธีของเราเลือกสารได้ดี" ไม่มีความหมายถ้าไม่มีอะไรให้เทียบ
เพราะเกณฑ์ว่า "ดี" ถูกนิยามโดยเราเอง วิธีง่าย ๆ อย่างการสุ่มก็อาจได้ผลพอกัน
ถ้าปัญหาไม่ยากจริง

ไฟล์นี้จึงเลือกสารด้วยวิธีอื่น ๆ บน **ข้อมูลชุดเดียวกันเป๊ะ** แล้วให้ตอนที่ 10
เป็นคนตัดสินว่าวิธีไหนดีกว่าด้วยตัวเลขเดียวกัน

🔴 กติกาที่ห้ามละเมิด: กลุ่มเดียวกัน จำนวนเท่ากัน
---------------------------------------------------------------------------
ทุกวิธีต้องเลือกจาก **กลุ่มผู้สมัครชุดเดียวกัน** และคืนจำนวน **K เท่ากัน**

ถ้าวิธีหนึ่งเลือกจากสารทั้งหมดแต่อีกวิธีเลือกจากเฉพาะตัวที่ผ่านเกณฑ์แล้ว
การเทียบจะไม่ยุติธรรมตั้งแต่ต้น และตัวเลขที่ได้จะไม่มีความหมาย
เป็นความผิดพลาดที่พบบ่อยมากในงานประเภทนี้ และมองไม่เห็นจากผลลัพธ์

ไฟล์นี้จึงรับ "แถวที่จัดอันดับแล้ว" จากตอนที่ 8 เป็นอินพุตเดียว
ทุกวิธีอ่านจากรายการเดียวกันนั้น ไม่มีใครไปโหลดข้อมูลเองได้

ห้าวิธีที่เทียบ
---------------------------------------------------------------------------
1. **สุ่ม (x100)**      ขอบล่างสุด ถ้าวิธีเราไม่ชนะการสุ่มก็จบ
                        ทำซ้ำ 100 ครั้งเพื่อให้ได้การกระจาย ไม่ใช่เลขเดียว
2. **Tanimoto**         เลือกตัวที่คล้ายซอราเฟนิบที่สุด — แทนความคิดที่ว่า
                        "อะไรที่คล้ายยาที่ใช้ได้จริง ก็น่าจะใช้ได้"
3. **C-RAF อย่างเดียว** วัตถุประสงค์เดียว — แทนวิธีทำ virtual screening ปกติ
                        ที่ดูแค่เป้าหมายหลัก ไม่สนผลข้างเคียง
4. **RSPI อย่างเดียว**  รวมสองเป้าหมายเป็นเลขเดียวแล้วเรียง ไม่ใช้ Pareto
                        🔴 ตัวนี้สำคัญที่สุด เพราะมันแยกให้เห็นว่า
                        "การใช้ Pareto front" เพิ่มอะไรเหนือ "การรวมเป็นเลขเดียว"
5. **ผลรวมถ่วงน้ำหนัก** กวาดค่าน้ำหนักหลายค่า — เพราะถ้ากวาดครบทุกน้ำหนักแล้ว
                        ยังสู้ Pareto ไม่ได้ แปลว่าปัญหานี้แปลงเป็นเลขเดียวไม่ได้จริง
                        ซึ่งเป็นข้อโต้แย้งหลักที่งานนี้ต้องตอบ

และวิธีของเราเอง (**pareto**) ถูกใส่ไว้ในไฟล์ผลลัพธ์ด้วย เพื่อให้ตอนที่ 10
อ่านไฟล์เดียวแล้วเทียบได้ทั้งหมด ไม่ต้องไปประกอบเอง

ใช้งาน
---------------------------------------------------------------------------
    python -m src.cli baselines
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from .errors import SetupError
from .rank import rspi_variant_from_config

# ชื่อวิธีทั้งหมด เรียงตามลำดับที่จะแสดงในรายงาน
# วิธีของเราอยู่บนสุดเพื่อให้เทียบกับที่เหลือได้ทันที
METHOD_ORDER = [
    "pareto",
    "random",
    "tanimoto",
    "craf_only",
    "rspi_only",
    "constraint_only",
    "weighted_sum",
]

#: วิธีพื้นฐานห้าวิธีที่ข้อเสนอข้อ 6.3 ข้อ 7 กำหนดไว้
#: ไม่รวม weighted_sum ซึ่งเราเพิ่มเข้ามาเอง และไม่รวม pareto ซึ่งเป็นวิธีของเรา
#:
#: 🔴 constraint_only สำคัญเป็นพิเศษ ข้อเสนอระบุเหตุผลไว้ชัดว่า
#: "เพื่อแยกผลของการกรองด้วยเงื่อนไขออกจากผลของการจัดอันดับแบบ Pareto"
#: ถ้าไม่มีวิธีนี้ จะอ้างไม่ได้เลยว่าผลที่ดีมาจากแนวคิด Pareto
#: เพราะอาจมาจากการกรองด้วยเงื่อนไขเทียบซอราเฟนิบล้วน ๆ ก็ได้
PROPOSAL_BASELINES = (
    "random", "tanimoto", "craf_only", "rspi_only", "constraint_only",
)

METHOD_LABELS = {
    "pareto": "Pareto front + crowding (วิธีของเรา)",
    "random": "สุ่ม",
    "tanimoto": "ความคล้ายซอราเฟนิบ (Tanimoto)",
    "craf_only": "เปอร์เซ็นไทล์ C-RAF อย่างเดียว",
    "rspi_only": "RSPI อย่างเดียว (ไม่ใช้ Pareto)",
    "constraint_only": "กรองเงื่อนไขอย่างเดียว แล้วสุ่ม",
    "weighted_sum": "ผลรวมถ่วงน้ำหนัก",
}


@dataclass
class Selection:
    """ชุดที่วิธีหนึ่งเลือกได้ ที่ค่า K หนึ่งค่า"""
    method: str
    k: int
    molecule_ids: list[int]
    n_passing: int = 0              # ในชุดนี้ผ่านเกณฑ์กี่ตัว
    detail: dict[str, Any] = field(default_factory=dict)


@dataclass
class BaselineReport:
    pool_size: int = 0
    k_values: list[int] = field(default_factory=list)
    seed: int = 0
    n_random_repeats: int = 0
    weights: list[float] = field(default_factory=list)
    selections: list[Selection] = field(default_factory=list)
    # สุ่มเก็บทุกครั้งที่ทำซ้ำ เพราะตอนที่ 10 ต้องใช้ทั้งการกระจาย
    random_repeats: dict[str, list[list[int]]] = field(default_factory=dict)
    constraint_repeats: dict[str, list[list[int]]] = field(default_factory=dict)

    def by_method(self, method: str) -> list[Selection]:
        return [s for s in self.selections if s.method == method]


# ===========================================================================
# ความคล้ายกับซอราเฟนิบ
# ===========================================================================

def add_tanimoto(
    rows: Sequence[Mapping[str, Any]], config: Mapping[str, Any]
) -> list[dict[str, Any]]:
    """
    เติมค่าความคล้ายซอราเฟนิบให้ทุกแถว

    ใช้ลายนิ้วมือและรัศมีชุดเดียวกับที่ใช้ตอนสร้างไลบรารี (จาก config)
    ถ้าใช้คนละชุด ค่าที่ได้จะเทียบกับตัวเลขในรายงานตอนที่ 1 ไม่ได้
    """
    from rdkit import Chem, DataStructs

    from .filters import _morgan_generator, reference_fingerprint

    fcfg = config["filters"]
    gen = _morgan_generator(int(fcfg["morgan_radius"]), int(fcfg["morgan_bits"]))
    ref_fp = reference_fingerprint(config)

    out: list[dict[str, Any]] = []
    for r in rows:
        row = dict(r)
        mol = Chem.MolFromSmiles(row.get("smiles") or "")
        row["tanimoto"] = (
            DataStructs.TanimotoSimilarity(ref_fp, gen.GetFingerprint(mol))
            if mol is not None else 0.0)
        out.append(row)
    return out


# ===========================================================================
# การเลือก
# ===========================================================================

def select_top(
    rows: Sequence[Mapping[str, Any]],
    score: Callable[[Mapping[str, Any]], float],
    k: int,
) -> list[int]:
    """
    เลือก K ตัวที่คะแนนสูงสุด

    🔴 ตัดสินเสมอด้วย molecule_id เสมอ
    เมื่อคะแนนเท่ากันพอดี (ซึ่งเกิดบ่อยมากกับเปอร์เซ็นไทล์ที่ปัดทศนิยมแล้ว)
    ถ้าไม่กำหนดกติกาตัดสิน ลำดับจะขึ้นกับลำดับที่ข้อมูลเข้ามา
    ทำให้รันสองครั้งได้คนละชุด แล้วตัวเลขในรายงานจะทำซ้ำไม่ได้
    """
    order = sorted(rows, key=lambda r: (-score(r), int(r["molecule_id"])))
    return [int(r["molecule_id"]) for r in order[:k]]


def select_top_key(
    rows: Sequence[Mapping[str, Any]],
    key: Callable[[Mapping[str, Any]], tuple],
    k: int,
) -> list[int]:
    """
    เหมือน select_top() แต่รับ "คีย์หลายชั้น" ที่เรียงจากน้อยไปมากแล้วดีที่สุดขึ้นก่อน

    ใช้กับ RSPI ซึ่งตัวตัดสินเสมอต้องเป็นคีย์ชั้นสอง ไม่ใช่ตัวเลขจิ๋ว ๆ
    ที่บวกเข้าไป (เหตุผลเต็มอยู่ใน rank.rspi_pw_sort_key)
    """
    order = sorted(rows, key=lambda r: (*key(r), int(r["molecule_id"])))
    return [int(r["molecule_id"]) for r in order[:k]]


def select_random(
    rows: Sequence[Mapping[str, Any]], k: int, rng: random.Random
) -> list[int]:
    """สุ่มหยิบ K ตัวโดยไม่ซ้ำ — เรียงผลลัพธ์เพื่อให้เทียบไฟล์กันได้"""
    ids = [int(r["molecule_id"]) for r in rows]
    return sorted(rng.sample(ids, min(k, len(ids))))


def weighted_score(row: Mapping[str, Any], weight: float) -> float:
    """
    รวมสองเป้าหมายเป็นคะแนนเดียวด้วยน้ำหนัก w

        score = w * (เปอร์เซ็นไทล์ C-RAF) + (1-w) * (100 - เปอร์เซ็นไทล์ VEGFR2)

    🔴 ต้องกลับทิศของ VEGFR2 ก่อน เพราะสองเป้าหมายไปคนละทาง:
    C-RAF ยิ่งสูงยิ่งดี (อยากให้จับแน่น) แต่ VEGFR2 ยิ่งต่ำยิ่งดี (อยากให้จับหลวม)
    ถ้าบวกตรง ๆ โดยไม่กลับทิศ จะกลายเป็นรางวัลให้ตัวที่จับ VEGFR2 แน่น
    ซึ่งตรงข้ามกับเป้าหมายของโครงงานทั้งหมด
    """
    return (weight * float(row["percentile_craf"])
            + (1.0 - weight) * (100.0 - float(row["percentile_vegfr2"])))


def count_passing(
    rows: Sequence[Mapping[str, Any]], ids: Sequence[int]
) -> int:
    """ในชุดที่เลือกมา มีกี่ตัวที่ผ่านเกณฑ์เทียบซอราเฟนิบ"""
    passing = {int(r["molecule_id"]) for r in rows if int(r.get("passes", 0))}
    return sum(1 for i in ids if i in passing)


# ===========================================================================
# เดินทุกวิธี
# ===========================================================================

def run_baselines(
    rows: Sequence[Mapping[str, Any]],
    config: Mapping[str, Any],
) -> BaselineReport:
    """
    เดินทุกวิธีบนกลุ่มเดียวกัน แล้วคืนผลทั้งหมด

    `rows` ต้องมาจาก rank_results.build_ranking เรียงลำดับไว้แล้ว
    (แถวแรกคืออันดับ 1 ของวิธีเรา) และต้องมีคอลัมน์
    molecule_id / smiles / percentile_craf / percentile_vegfr2 / rspi / passes
    """
    required = {"molecule_id", "smiles", "percentile_craf",
                "percentile_vegfr2", "rspi", "passes"}
    if not rows:
        raise SetupError(
            "ไม่มีผู้สมัครให้เปรียบเทียบ — ต้องรัน rank ให้สำเร็จก่อน")
    missing = required - set(rows[0].keys())
    if missing:
        raise SetupError(
            "แถวที่ส่งมาขาดคอลัมน์ {} — ต้องมาจากขั้นตอน rank"
            .format(", ".join(sorted(missing))))

    acfg = config["analysis"]
    k_values = [int(k) for k in acfg["k_values"]]
    n_repeats = int(acfg["random_baseline_repeats"])
    weights = [float(w) for w in acfg["weighted_sum_weights"]]
    seed = int(acfg["random_seed"])
    # 🔴 baseline "rspi_only" ต้องใช้สูตรเดียวกับวิธีของเรา ไม่งั้นการเทียบ
    # จะปนสองเรื่อง คือ Pareto ดีกว่าหรือเปล่า กับสูตรไหนดีกว่า
    rspi_sort_key = rspi_variant_from_config(config)[1]

    enriched = add_tanimoto(rows, config)
    report = BaselineReport(
        pool_size=len(enriched), k_values=k_values, seed=seed,
        n_random_repeats=n_repeats, weights=weights)

    # ลำดับของวิธีเราคือลำดับของแถวที่รับเข้ามา (front -> crowding -> rspi)
    pareto_order = [int(r["molecule_id"]) for r in enriched]

    for k in k_values:
        k_eff = min(k, len(enriched))

        def add(method: str, ids: Sequence[int], **detail: Any) -> None:
            report.selections.append(Selection(
                method=method, k=k_eff, molecule_ids=list(ids),
                n_passing=count_passing(enriched, ids), detail=detail))

        add("pareto", pareto_order[:k_eff])
        add("tanimoto", select_top(enriched, lambda r: float(r["tanimoto"]), k_eff))
        add("craf_only",
            select_top(enriched, lambda r: float(r["percentile_craf"]), k_eff))
        # 🔴 ใช้ตัวตัดสินเสมอตัวเดียวกับวิธีเรา ไม่งั้นการเทียบไม่ยุติธรรม
        # วิธีเราได้ลำดับที่มีเหตุผล ส่วน baseline ได้ลำดับที่บังเอิญ
        add("rspi_only", select_top_key(
            enriched,
            lambda r: rspi_sort_key(float(r["percentile_craf"]),
                                    float(r["percentile_vegfr2"])),
            k_eff))

        # ---- สุ่ม: ทำซ้ำหลายครั้งเพื่อให้ได้การกระจาย ----
        # seed ผูกกับ K ด้วย เพื่อให้แต่ละ K ได้ชุดของตัวเอง
        # แต่ยังทำซ้ำได้เหมือนเดิมทุกครั้งที่รัน
        rng = random.Random(seed + k_eff)
        repeats = [select_random(enriched, k_eff, rng) for _ in range(n_repeats)]
        report.random_repeats[str(k_eff)] = repeats
        add("random", repeats[0], n_repeats=n_repeats,
            note="ชุดแรกจาก {} ครั้ง — ดูการกระจายทั้งหมดที่ random_repeats"
                 .format(n_repeats))

        # ---- กรองเงื่อนไขอย่างเดียว แล้วสุ่มจากตัวที่ผ่าน ----
        # 🔴 ห้ามเรียงตามลำดับของวิธีเรา
        # วิธีนี้มีไว้วัดว่า "ถ้ากรองด้วยเงื่อนไขแล้วหยิบมั่ว ๆ จะได้แค่ไหน"
        # ถ้าหยิบตามลำดับ Pareto ผลจะออกมาเท่ากับวิธีเราเสมอ สรุปอะไรไม่ได้
        passing_rows = [r for r in enriched if int(r["passes"])]
        n_cons = min(k_eff, len(passing_rows))
        rng_c = random.Random(seed + 1000 + k_eff)
        cons_repeats = [select_random(passing_rows, n_cons, rng_c)
                        for _ in range(n_repeats)]
        report.constraint_repeats[str(k_eff)] = cons_repeats
        add("constraint_only", cons_repeats[0] if cons_repeats else [],
            n_repeats=n_repeats, n_pool=len(passing_rows),
            note="สุ่มจากตัวที่ผ่านเงื่อนไข {} ตัว — ชุดแรกจาก {} ครั้ง"
                 .format(len(passing_rows), n_repeats))

        # ---- ผลรวมถ่วงน้ำหนัก: กวาดทุกน้ำหนัก ----
        for w in weights:
            add("weighted_sum",
                select_top(enriched, lambda r, w=w: weighted_score(r, w), k_eff),
                weight=w)

    return report


def _short_by_design(sel: Selection) -> bool:
    """
    ข้อยกเว้นเดียวของกติก "ทุกวิธีต้องเลือกเท่ากัน"

    constraint_only เลือกได้เฉพาะจากตัวที่ผ่านเงื่อนไขเทียบซอราเฟนิบ
    ถ้ามีตัวผ่านน้อยกว่า K มันเลือกครบ K ไม่ได้จริง ๆ ไม่ใช่บั๊ก
    และการเติมตัวที่ไม่ผ่านเข้าไปให้ครบจะทำให้มันไม่ใช่ constraint_only อีก

    🔴 ยกเว้นเฉพาะกรณีที่กลุ่มเล็กกว่า K จริงเท่านั้น
    ถ้ามีตัวผ่านมากพอแต่ยังเลือกมาไม่ครบ แปลว่าโค้ดผิด ต้องล้มเหมือนเดิม
    และต้องรายงานจำนวนที่เลือกได้จริงทุกครั้ง ไม่ใช่ปล่อยผ่านเงียบ ๆ
    """
    if sel.method != "constraint_only":
        return False
    pool = sel.detail.get("n_pool")
    if pool is None:
        return False
    return len(sel.molecule_ids) == min(sel.k, int(pool))


def validate_fairness(report: BaselineReport) -> None:
    """
    🔴 ตรวจกติกาที่ห้ามละเมิด ก่อนเขียนไฟล์

    ถ้าวิธีไหนเลือกมาไม่เท่ากัน หรือเลือกสารที่ไม่ได้อยู่ในกลุ่ม
    การเปรียบเทียบจะไม่ยุติธรรมและตัวเลขทั้งหมดจะไม่มีความหมาย
    ให้พังตรงนี้ ดีกว่าปล่อยให้ไปโผล่เป็นตัวเลขสวย ๆ ในรายงาน
    """
    for s in report.selections:
        if len(s.molecule_ids) != s.k and not _short_by_design(s):
            raise SetupError(
                "วิธี {} ที่ K={} เลือกมา {} ตัว ไม่เท่ากับ K "
                "— การเปรียบเทียบจะไม่ยุติธรรม"
                .format(s.method, s.k, len(s.molecule_ids)))
        if len(set(s.molecule_ids)) != len(s.molecule_ids):
            raise SetupError(
                "วิธี {} ที่ K={} เลือกสารซ้ำกัน".format(s.method, s.k))

    for k, repeats in report.random_repeats.items():
        for i, ids in enumerate(repeats):
            if len(ids) != int(k) or len(set(ids)) != len(ids):
                raise SetupError(
                    "การสุ่มครั้งที่ {} ที่ K={} ได้ชุดที่ไม่ถูกต้อง".format(i, k))


# ===========================================================================
# รายงานและไฟล์ผลลัพธ์
# ===========================================================================

def format_report(report: BaselineReport) -> str:
    lines = ["=" * 70,
             "ตอนที่ 9 — วิธีเปรียบเทียบ",
             "=" * 70,
             "",
             "  กลุ่มผู้สมัคร (ทุกวิธีเลือกจากกลุ่มนี้)  {:>8,} ตัว".format(
                 report.pool_size),
             "  ค่า K ที่ทดสอบ                          {}".format(
                 ", ".join(str(k) for k in report.k_values)),
             "  สุ่มซ้ำ                                  {} ครั้ง".format(
                 report.n_random_repeats),
             "  น้ำหนักที่กวาด                           {}".format(
                 ", ".join("{:g}".format(w) for w in report.weights)),
             "  seed                                     {}".format(report.seed),
             ""]

    for k in report.k_values:
        k_eff = min(k, report.pool_size)
        lines += ["-" * 70,
                  "K = {}".format(k_eff),
                  "",
                  "  {:<42}{:>10}{:>14}".format("วิธี", "ผ่านเกณฑ์", "คิดเป็น")]
        for method in METHOD_ORDER:
            for s in report.selections:
                if s.method != method or s.k != k_eff:
                    continue
                label = METHOD_LABELS[method]
                if method == "weighted_sum":
                    label += " w={:g}".format(s.detail["weight"])
                pct = 100.0 * s.n_passing / s.k if s.k else 0.0
                lines.append("  {:<42}{:>10,}{:>13.1f}%".format(
                    label[:42], s.n_passing, pct))
        lines.append("")

    lines += [
        "-" * 70,
        "🔴 อย่าอ่านตารางนี้เป็นคำตัดสิน",
        "",
        "คอลัมน์ 'ผ่านเกณฑ์' เข้าข้างวิธีของเราโดยโครงสร้าง เพราะวิธีของเรา",
        "เรียงตัวที่ผ่านเกณฑ์ขึ้นก่อนอยู่แล้ว การได้ 100% จึงเป็นผลของนิยาม",
        "ไม่ใช่หลักฐานว่าดีกว่า ถ้าเอาตัวเลขนี้ไปเขียนรายงานว่าชนะ จะถูกแย้งทันที",
        "",
        "ตารางนี้มีไว้ดูว่าแต่ละวิธีหยิบอะไรมาเท่านั้น",
        "คำตัดสินจริงอยู่ที่ตอนที่ 10 ซึ่งวัดด้วย Recall@K เทียบฤทธิ์จริงจาก ChEMBL",
        "พร้อมช่วงความเชื่อมั่นจาก bootstrap — เป็นเกณฑ์ที่ไม่ได้นิยามโดยวิธีใดวิธีหนึ่ง",
        "=" * 70,
    ]
    return "\n".join(lines)


def write_report(report: BaselineReport, path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "pool_size": report.pool_size,
        "k_values": report.k_values,
        "seed": report.seed,
        "n_random_repeats": report.n_random_repeats,
        "weights": report.weights,
        "selections": [asdict(s) for s in report.selections],
        "random_repeats": report.random_repeats,
    }
    with open(p, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)
    return p


# ===========================================================================
# CLI
# ===========================================================================

def main(argv: Sequence[str] | None = None) -> int:
    from .db import Database, load_config
    from .rank_results import build_ranking

    ap = argparse.ArgumentParser(
        prog="python -m src.cli baselines",
        description="ตอนที่ 9 — เลือกสารด้วยวิธีเปรียบเทียบ 5 วิธี บนกลุ่มเดียวกัน")
    ap.add_argument("--config", default="config/config.yaml")
    ap.add_argument("--out", default="data/processed/baselines.json")
    args = ap.parse_args(list(argv) if argv is not None else None)

    config = load_config(args.config)
    db = Database(config["paths"]["database"], config=config)
    try:
        rows, _ranking = build_ranking(db, config)
    except SetupError as exc:
        print("ยังทำขั้นตอนนี้ไม่ได้: {}".format(exc), file=sys.stderr)
        return 1
    finally:
        db.close()

    report = run_baselines(rows, config)
    validate_fairness(report)
    print(format_report(report))
    out = write_report(report, args.out)
    print()
    print("เขียนผลแล้ว -> {}".format(out))
    print("ขั้นต่อไป: python -m src.cli evaluate")
    return 0


if __name__ == "__main__":                                 # pragma: no cover
    sys.exit(main())
