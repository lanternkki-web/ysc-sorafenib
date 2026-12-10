# -*- coding: utf-8 -*-
"""
rank_results.py — จัดอันดับอนุพันธ์จากคะแนน docking จริง (ตอนที่ 8)

นี่คือผลลัพธ์สุดท้ายของโครงงาน
---------------------------------------------------------------------------
ตอบคำถามที่เป็นชื่อโครงงานโดยตรง: อนุพันธ์ตัวไหนจับ C-RAF ได้ไม่แย่กว่า
ซอราเฟนิบ **และ** จับ VEGFR2 ได้อ่อนลงจริง (เพื่อลดผลข้างเคียง HFSR)

ลำดับการคำนวณ
---------------------------------------------------------------------------
    คะแนน docking ดิบ (kcal/mol)
      -> เปอร์เซ็นไทล์เทียบ "สารที่รู้ฤทธิ์จริง" ของเป้าหมายนั้น
      -> RSPI = percentile_CRAF - percentile_VEGFR2 (สูตรที่รายงาน)
         (PW-RSPI = (C/100)^2 * (100 - V) คำนวณคู่กันเสมอเป็นทางเลือกที่ทดสอบแล้ว)
      -> คัดด้วยเงื่อนไขเทียบซอราเฟนิบ
      -> จัดชั้น Pareto + crowding distance (กลไกเดียวกับ NSGA-II)
      -> อันดับสุดท้าย

ทำไมต้องแปลงเป็นเปอร์เซ็นไทล์ก่อน
---------------------------------------------------------------------------
คะแนน Vina ดิบเทียบข้ามเป้าหมายไม่ได้ C-RAF กับ VEGFR2 มีขนาดโพรงต่างกัน
คะแนน -10 ที่ VEGFR2 จึงไม่ได้ "ดีเท่า" คะแนน -10 ที่ C-RAF
การเทียบกับสารที่รู้ฤทธิ์จริงของแต่ละเป้าหมายทำให้สองตัวเลขอยู่บนสเกลเดียวกัน

🔴 ใช้คะแนน docking จริงเท่านั้น
---------------------------------------------------------------------------
ค่าที่โมเดล surrogate ทำนายไว้ **ห้ามเข้ามาในขั้นตอนนี้เด็ดขาด**
(README หลักการออกแบบข้อ 4) โมดูลนี้จึงอ่านจากตาราง scores อย่างเดียว
ไม่แตะตาราง predictions เลย

วิธีใช้
---------------------------------------------------------------------------
    python -m src.cli rank
    python -m src.cli rank --top 50
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from .errors import SetupError

RANKED_FIELDS = [
    "rank", "molecule_id", "inchikey", "smiles", "source",
    "affinity_craf", "affinity_vegfr2",
    "percentile_craf", "percentile_vegfr2", "rspi", "rspi_pw",
    "passes", "front_rank", "crowding",
]


@dataclass
class RankingReport:
    n_reference_craf: int = 0
    n_reference_vegfr2: int = 0
    n_candidates: int = 0
    n_missing_a_target: int = 0
    n_passing: int = 0
    front_size: int = 0
    hypervolume: float = 0.0
    sorafenib_found: bool = False
    sorafenib_percentile_craf: float = 0.0
    sorafenib_percentile_vegfr2: float = 0.0
    rspi_variant: str = ""
    rspi_formula: str = ""
    receptor_craf: str = ""
    receptor_vegfr2: str = ""
    written: list[str] = field(default_factory=list)

    def summary(self) -> str:
        lines = ["จัดอันดับอนุพันธ์จากคะแนน docking จริง", ""]
        lines += [
            "  {:<44} {:>8,}".format(
                "สารอ้างอิง C-RAF ({})".format(self.receptor_craf),
                self.n_reference_craf),
            "  {:<44} {:>8,}".format(
                "สารอ้างอิง VEGFR2 ({})".format(self.receptor_vegfr2),
                self.n_reference_vegfr2),
            "",
            "  {:<44} {:>8,}".format("ผู้สมัครที่มีคะแนนครบสองเป้าหมาย", self.n_candidates),
        ]
        if self.n_missing_a_target:
            lines.append("  {:<44} {:>8,}".format(
                "ตัดออกเพราะมีคะแนนไม่ครบ", self.n_missing_a_target))

        lines += [
            "",
            "  {:<44} {:>8}".format("สูตรที่ใช้เรียงอันดับ", self.rspi_variant),
            "    " + self.rspi_formula,
            "",
            "ซอราเฟนิบ (จุดอ้างอิงของเกณฑ์)",
            "  {:<44} {:>8.1f}".format("เปอร์เซ็นไทล์ C-RAF", self.sorafenib_percentile_craf),
            "  {:<44} {:>8.1f}".format("เปอร์เซ็นไทล์ VEGFR2", self.sorafenib_percentile_vegfr2),
            "",
            "เกณฑ์: percentile_CRAF >= ของซอราเฟนิบ และ percentile_VEGFR2 < ของซอราเฟนิบ",
            "  {:<44} {:>8,}".format("ผ่านเกณฑ์ทั้งสองข้อ", self.n_passing),
            "  {:<44} {:>8,}".format("อยู่บน Pareto front ชั้นแรก", self.front_size),
            "  {:<44} {:>8.1f}".format("hypervolume (เทียบซอราเฟนิบ)", self.hypervolume),
        ]
        if self.n_passing == 0:
            lines += [
                "",
                "⚠️  ไม่มีอนุพันธ์ตัวไหนผ่านเกณฑ์ทั้งสองข้อ",
                "   นี่เป็นผลที่ต้องรายงานตามตรง ไม่ใช่ความผิดพลาดของโปรแกรม",
                "   แปลว่าในไลบรารีชุดนี้ยังไม่พบตัวที่ดีกว่าซอราเฟนิบทั้งสองด้านพร้อมกัน",
            ]
        return "\n".join(lines)


# ===========================================================================
# การอ่านข้อมูล
# ===========================================================================

def _receptor_for_target(config: Mapping[str, Any], target: str) -> str:
    """หา receptor ชุดที่ 1 ของเป้าหมายนี้จาก config ไม่ฝังชื่อไว้ในโค้ด"""
    for name, rec in (config.get("receptors") or {}).items():
        if rec.get("target") == target and int(rec.get("set", 0)) == 1:
            return name
    raise SetupError("หา receptor ชุดที่ 1 ของ {} ใน config ไม่ได้".format(target))


def load_affinities(db, receptor_name: str,
                    seed: int | None = None) -> dict[int, dict[str, Any]]:
    """
    คืน molecule_id -> {affinity, smiles, inchikey, source} ของ receptor นี้

    อ่านจากตาราง scores เท่านั้น ไม่แตะ predictions
    เพราะการจัดอันดับต้องใช้คะแนนที่คำนวณจริงเท่านั้น

    ถ้าโมเลกุลหนึ่งมีหลายโครงสร้าง (protonation state) เอาคะแนนที่ดีที่สุด
    ซึ่งคือค่าที่ติดลบมากที่สุด ตามหลักว่าโมเลกุลจะอยู่ในสถานะที่จับได้ดีที่สุด

    🔴 ต้องกรอง seed ด้วย ไม่งั้น "เอาค่าที่ดีที่สุด" กินข้าม seed (ธ.ค. 2569)
    ------------------------------------------------------------------
    MIN() ข้างบนตั้งใจให้เลือกระหว่าง *โครงสร้าง* ของโมเลกุลเดียวกัน
    แต่ตอน seed-variance เรา dock โมเลกุล 98 ตัวซ้ำด้วย seed 42–46
    คะแนนทั้งห้าเข้าตาราง scores หมด MIN() จึงกลายเป็น "ดีที่สุดใน 5 ครั้ง"
    เฉพาะกับ 98 ตัวนั้น ส่วนอีก 3,200 ตัวได้ครั้งเดียว

    วัดจริงบนฐานข้อมูลนี้: 98 ตัวที่มีหลาย seed มีช่วงกว้างระหว่างค่าดี
    ที่สุดกับแย่ที่สุด มัธยฐาน 0.40 kcal/mol (C-RAF) และ 0.56 (VEGFR2)
    ขณะที่ความต่างระหว่างอันดับที่ติดกันคือ 0.023 kcal/mol — ของแถมนี้
    จึงใหญ่กว่าความละเอียดของอันดับราว 17 เท่า และเป็นอคติที่ให้เฉพาะ
    โมเลกุลที่บังเอิญถูกเลือกไปทำ seed-variance (ซึ่งคือตัวที่เคยติด
    อันดับต้น ๆ อยู่แล้ว) จึงเป็นการให้รางวัลตัวเองเป็นวงกลม

    ค่าเริ่มต้นจึงเป็น seed ของ docking ใน config (42) ส่งค่า None เข้ามา
    เมื่อต้องการพฤติกรรมเดิมคือรวมทุก seed เช่นในการวิเคราะห์ seed-variance
    """
    sql = """
        SELECT m.id AS molecule_id, m.smiles AS smiles, m.inchikey AS inchikey,
               m.source AS source, MIN(s.affinity) AS affinity
          FROM scores s
          JOIN jobs j       ON j.id = s.job_id
          JOIN structures st ON st.id = j.structure_id
          JOIN molecules m  ON m.id = st.molecule_id
          JOIN receptors r  ON r.id = j.receptor_id
         WHERE r.name = ?
    """
    params: list[Any] = [receptor_name]
    if seed is not None:
        sql += "   AND j.seed = ?\n"
        params.append(int(seed))
    sql += " GROUP BY m.id"
    rows = db.conn.execute(sql, tuple(params)).fetchall()
    return {
        int(r["molecule_id"]): {
            "affinity": float(r["affinity"]), "smiles": r["smiles"],
            "inchikey": r["inchikey"], "source": r["source"] or "",
        }
        for r in rows
    }


def sorafenib_inchikey(config: Mapping[str, Any]) -> str:
    """
    InChIKey ของซอราเฟนิบหลังผ่านการปรับมาตรฐานชุดเดียวกับไลบรารี

    ต้องปรับมาตรฐานก่อนเทียบ ไม่ใช่ใช้ค่าใน config ตรง ๆ เพราะโมเลกุล
    ในฐานข้อมูลถูกปรับมาตรฐานมาแล้ว ถ้าเทียบคนละรูปจะหาไม่เจอ
    """
    from .standardize import standardize_smiles

    smiles = config["chemistry"]["reference_ligand"]["smiles"]
    return standardize_smiles(smiles, config).inchikey


# ===========================================================================
# การจัดอันดับ
# ===========================================================================

def build_ranking(db, config: Mapping[str, Any]) -> tuple[list[dict], RankingReport]:
    """
    จัดอันดับผู้สมัครทั้งหมด คืน (แถวที่เรียงแล้ว, รายงาน)

    แถวแรกคืออันดับ 1 เรียงตามชั้น Pareto ก่อน แล้วตามด้วย crowding distance
    (กระจายตัวมากมาก่อน) แล้วจึงตาม RSPI
    """
    from .rank import (DEFAULT_RSPI_VARIANT, hypervolume, rank_molecules,
                       to_percentiles, rspi_variant_from_config)

    # สูตร RSPI ที่ใช้เรียงอันดับ มาจาก config analysis.rspi.variant
    _value_fn, sort_key, variant_label = rspi_variant_from_config(config)
    variant_name = ((config.get("analysis") or {}).get("rspi") or {}
                    ).get("variant", DEFAULT_RSPI_VARIANT)

    craf_name = _receptor_for_target(config, "CRAF")
    vegfr2_name = _receptor_for_target(config, "VEGFR2")
    report = RankingReport(receptor_craf=craf_name, receptor_vegfr2=vegfr2_name,
                           rspi_variant=str(variant_name),
                           rspi_formula=variant_label)

    # seed มาตรฐานของการ dock — กันไม่ให้คะแนนจาก seed-variance เข้ามาปน
    dock_seed = (config.get("docking") or {}).get("seed")
    craf = load_affinities(db, craf_name, dock_seed)
    vegfr2 = load_affinities(db, vegfr2_name, dock_seed)

    ref_craf = [v["affinity"] for v in craf.values() if v["source"] == "reference"]
    ref_vegfr2 = [v["affinity"] for v in vegfr2.values() if v["source"] == "reference"]
    report.n_reference_craf = len(ref_craf)
    report.n_reference_vegfr2 = len(ref_vegfr2)

    if not ref_craf or not ref_vegfr2:
        raise SetupError(
            "ยังไม่มีคะแนน docking ของสารอ้างอิง จึงแปลงเป็นเปอร์เซ็นไทล์ไม่ได้\n"
            "  C-RAF {} ตัว / VEGFR2 {} ตัว\n"
            "  ขั้นตอนก่อนหน้า: reference-set -> load-reference -> enqueue -> dock"
            .format(len(ref_craf), len(ref_vegfr2)))

    # ---- ผู้สมัคร: ไม่ใช่สารอ้างอิง และต้องมีคะแนนครบทั้งสองเป้าหมาย ----
    # 🔴 สองกลุ่มนี้ไม่ใช่ผู้สมัคร และเหตุผลต่างกัน
    #   reference  = ใช้สร้างสเกลเปอร์เซ็นไทล์ ถ้านับเป็นผู้สมัครด้วย
    #                จะกลายเป็นวัดตัวเองด้วยสเกลที่ตัวเองสร้าง
    #   validation = ยาที่มีอยู่แล้วและมีฤทธิ์วัดจริง ใช้เป็นเกณฑ์กลางในตอนที่ 10
    #                ถ้านับเป็นผู้สมัคร ตารางอันดับจะกลายเป็นว่าเรา "ค้นพบ"
    #                ยาที่คนอื่นค้นพบไปแล้ว ซึ่งไม่ใช่ผลงานของโครงงานนี้
    NON_CANDIDATE = {"reference", "validation"}

    candidate_ids = [
        mid for mid, v in craf.items()
        if v["source"] not in NON_CANDIDATE and mid in vegfr2
    ]
    incomplete = [
        mid for mid, v in craf.items()
        if v["source"] not in NON_CANDIDATE and mid not in vegfr2
    ]
    incomplete += [
        mid for mid, v in vegfr2.items()
        if v["source"] not in NON_CANDIDATE and mid not in craf
    ]
    report.n_missing_a_target = len(set(incomplete))
    candidate_ids.sort()

    if not candidate_ids:
        raise SetupError(
            "ไม่มีผู้สมัครที่มีคะแนนครบทั้งสองเป้าหมาย — ตรวจว่า dock ครบหรือยัง")

    pct_craf = to_percentiles([craf[m]["affinity"] for m in candidate_ids], ref_craf)
    pct_vegfr2 = to_percentiles([vegfr2[m]["affinity"] for m in candidate_ids], ref_vegfr2)
    report.n_candidates = len(candidate_ids)

    # ---- ซอราเฟนิบ: จุดอ้างอิงของเกณฑ์ ----
    target_key = sorafenib_inchikey(config)
    position = {mid: i for i, mid in enumerate(candidate_ids)}
    sora_id = next(
        (m for m in candidate_ids if craf[m]["inchikey"] == target_key), None)
    if sora_id is None:
        # 🔴 ข้อความผิดพลาดต้องบอกคำสั่งที่แก้ได้ ไม่ใช่บอกแค่ว่าผิดอะไร
        #
        # โครงงานนี้มีคำสั่ง add-parent ที่มีไว้แก้เรื่องนี้โดยเฉพาะ
        # ถ้าไม่บอกชื่อคำสั่ง ผู้ใช้ต้องไปไล่หาเองจากรายการคำสั่งทั้งหมด
        # หรือกลับมาถาม ซึ่งเสียเวลาทั้งที่คำตอบรู้อยู่แล้วตั้งแต่ตอนเขียนโค้ด
        # 🔴 ต้องถามตาราง molecules ตรง ๆ ไม่ใช่ดูจาก craf
        # เพราะ craf มีเฉพาะโมเลกุลที่ "มีคะแนนแล้ว" ตัวที่เพิ่งเติมเข้ามา
        # ด้วย add-parent แต่ยังไม่ได้ dock จะไม่อยู่ในนั้น
        # ถ้าดูจาก craf จะบอกว่า "ยังไม่มีในไลบรารี" ทั้งที่เติมไปแล้ว
        # แล้วผู้ใช้จะรัน add-parent ซ้ำไปเรื่อย ๆ โดยไม่มีอะไรเปลี่ยน
        in_db = db.conn.execute(
            "SELECT 1 FROM molecules WHERE inchikey = ? LIMIT 1",
            (target_key,)).fetchone() is not None
        reason = ("มีซอราเฟนิบในฐานข้อมูลแล้ว แต่ยังไม่มีคะแนน docking ครบทั้งสองเป้าหมาย"
                  if in_db else "ยังไม่มีซอราเฟนิบอยู่ในไลบรารีเลย")
        raise SetupError(
            "หาซอราเฟนิบในผู้สมัครไม่เจอ จึงไม่มีจุดอ้างอิงของเกณฑ์\n"
            "  เกณฑ์ทั้งหมดวัดเทียบกับซอราเฟนิบ ถ้าไม่มีก็ตัดสินไม่ได้ว่าใครดีกว่า\n"
            "\n"
            "  สาเหตุ: {}\n"
            "\n"
            "  แก้ด้วยการรันตามลำดับนี้\n"
            "      python -m src.cli add-parent\n"
            "      python -m src.cli dock\n"
            "      python -m src.cli rank\n"
            .format(reason))

    report.sorafenib_found = True
    i_sora = position[sora_id]
    report.sorafenib_percentile_craf = pct_craf[i_sora]
    report.sorafenib_percentile_vegfr2 = pct_vegfr2[i_sora]

    ranked = rank_molecules(
        pct_craf, pct_vegfr2,
        reference_craf=report.sorafenib_percentile_craf,
        reference_vegfr2=report.sorafenib_percentile_vegfr2,
        apply_constraints=True,
    )

    report.n_passing = sum(1 for m in ranked if m.passes)
    report.front_size = sum(1 for m in ranked if m.front_rank == 1)

    front_points = [m.as_point() for m in ranked if m.front_rank == 1]
    if front_points:
        report.hypervolume = hypervolume(
            front_points,
            reference=(report.sorafenib_percentile_craf,
                       report.sorafenib_percentile_vegfr2),
        )

    # ---- เรียงลำดับสุดท้าย ----
    # ตัวที่ไม่ผ่านเกณฑ์ (front_rank = 0) ไปอยู่ท้ายสุด แต่ยังเก็บไว้ในไฟล์
    # เพื่อให้ตรวจย้อนได้ว่าทำไมถึงไม่ผ่าน ไม่ใช่หายไปเฉย ๆ
    order = sorted(
        range(len(ranked)),
        key=lambda i: (
            ranked[i].front_rank == 0,
            ranked[i].front_rank,
            -ranked[i].crowding,
            # 🔴 คีย์นี้ต้องเป็นตัวเดียวกับที่ select_top_k ใช้
            # ไม่งั้นตารางอันดับกับการเลือก K ตัวแรกจะบอกคนละอย่าง
            *sort_key(ranked[i].percentile_craf,
                      ranked[i].percentile_vegfr2),
        ),
    )

    rows: list[dict] = []
    for place, i in enumerate(order, start=1):
        mol_id = candidate_ids[i]
        m = ranked[i]
        rows.append({
            "rank": place,
            "molecule_id": mol_id,
            "inchikey": craf[mol_id]["inchikey"],
            "smiles": craf[mol_id]["smiles"],
            "source": craf[mol_id]["source"],
            "affinity_craf": round(craf[mol_id]["affinity"], 3),
            "affinity_vegfr2": round(vegfr2[mol_id]["affinity"], 3),
            "percentile_craf": round(m.percentile_craf, 2),
            "percentile_vegfr2": round(m.percentile_vegfr2, 2),
            "rspi": round(m.rspi, 2),
            "rspi_pw": round(m.rspi_pw, 4),
            "passes": int(m.passes),
            "front_rank": m.front_rank,
            "crowding": round(m.crowding, 4),
        })
    return rows, report


def write_ranking(rows: Sequence[Mapping[str, Any]], path: str | Path) -> Path:
    """เขียนตารางอันดับ ใส่ BOM ให้ Excel บน Windows อ่านภาษาไทยไม่เพี้ยน"""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with io.open(p, "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=RANKED_FIELDS)
        w.writeheader()
        w.writerows(rows)
    return p


# ===========================================================================
# CLI
# ===========================================================================

def main(argv: Sequence[str] | None = None) -> int:
    from .db import Database, load_config

    ap = argparse.ArgumentParser(
        description="ตอนที่ 8: จัดอันดับอนุพันธ์จากคะแนน docking จริง")
    ap.add_argument("--config", default="config/config.yaml")
    ap.add_argument("--out", default="data/processed/ranking.csv")
    ap.add_argument("--report", default="data/processed/ranking_summary.json")
    ap.add_argument("--top", type=int, default=20,
                    help="แสดงกี่อันดับแรกบนหน้าจอ")
    args = ap.parse_args(argv)

    config = load_config(args.config)
    db = Database(config["paths"]["database"], config=config)
    db.init_schema()

    rows, report = build_ranking(db, config)

    print("=" * 78)
    print(report.summary())
    print("=" * 78)

    top = [r for r in rows if r["passes"]][:args.top]
    if top:
        print()
        print("{} อันดับแรกที่ผ่านเกณฑ์".format(len(top)))
        print("{:<5}{:>10}{:>10}{:>9}{:>9}{:>8}  {}".format(
            "อันดับ", "C-RAF", "VEGFR2", "%C-RAF", "%VEGFR2", "RSPI", "InChIKey"))
        print("-" * 78)
        for r in top:
            print("{:<7}{:>8.2f}{:>10.2f}{:>9.1f}{:>9.1f}{:>8.1f}  {}".format(
                r["rank"], r["affinity_craf"], r["affinity_vegfr2"],
                r["percentile_craf"], r["percentile_vegfr2"], r["rspi"],
                r["inchikey"]))

    out = write_ranking(rows, args.out)
    report.written.append(str(out))
    print()
    print("เขียนตารางอันดับทั้งหมด {:,} แถว -> {}".format(len(rows), out))

    if args.report:
        p = Path(args.report)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {k: v for k, v in report.__dict__.items()}
        p.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print("เขียนสรุป -> {}".format(p))

    print()
    print("🔴 ตัวเลขทั้งหมดนี้มาจากคะแนน docking จริงเท่านั้น")
    print("   ไม่มีค่าที่โมเดล surrogate ทำนายปนอยู่เลย (หลักการออกแบบข้อ 4)")
    return 0


if __name__ == "__main__":                                 # pragma: no cover
    sys.exit(main())
